// The shared HTTP route table (net/httproute.mlir) with the production
// routes and the test routes (net/http_routes.mlir).
//
// test_http_route   registration (idempotent init, -22, -17), path cut at
//                   '?', dispatch: GET|HEAD / status page, POST / 405 with
//                   Allow = GET|HEAD, /bytes/<n> limits and its generated
//                   body, POST /echo content, GET /echo 405 Allow = POST,
//                   /ws over HTTP/3 501, over HTTP/1.1 without a head 400,
//                   HEAD /ws 405 Allow = GET, unknown paths 404 with the
//                   reason phrase as body
// test_http_pattern /bytes body bytes (i * 31 + (i >> 8)) & 255 against
//                   host-computed vectors at offsets 0, 250 and 16777210
// test_http_call   in-process local caller (http_call): GET / status
//                   page, GET /bytes/1000 body, POST /echo content, 404,
//                   405, /ws 501 (no HTTP/1.1 head), a body larger than
//                   the caller's buffer -EMSGSIZE
// Each returns 0 or the number of the first failing check.
module {
  llvm.mlir.global internal constant @t_pat0("\00\1F>]|\9B\BA\D9")
  llvm.mlir.global internal constant @t_pat250("Fe\84\A3\C2\E1\01 ?^}\9C")
  llvm.mlir.global internal constant @t_pat_big("Ed\83\A2\C1\E0\00\1F>]|\9B")
  llvm.mlir.global internal constant @p_root("/")
  llvm.mlir.global internal constant @p_rootq("/?q=1")
  llvm.mlir.global internal constant @p_b1000("/bytes/1000")
  llvm.mlir.global internal constant @p_bmax("/bytes/67108864")
  llvm.mlir.global internal constant @p_bover("/bytes/67108865")
  llvm.mlir.global internal constant @p_bnone("/bytes/")
  llvm.mlir.global internal constant @p_bbad("/bytes/12a")
  llvm.mlir.global internal constant @p_b007("/bytes/007")
  llvm.mlir.global internal constant @p_bq("/bytes/5?x")
  llvm.mlir.global internal constant @p_index("/index.html")
  llvm.mlir.global internal constant @p_x("x")
  llvm.mlir.global internal constant @p_echo("/echo")
  llvm.mlir.global internal constant @p_echoes("/echoes")
  llvm.mlir.global internal constant @p_ws("/ws")
  llvm.mlir.global internal constant @s_hello("hello")
  llvm.mlir.global internal constant @s_doctype("<!DOCTYPE html>")
  llvm.mlir.global internal constant @s_notfound("Not Found")

  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @http_route_add(i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @http_routes_init()
  func.func private @http_dispatch(!llvm.ptr, !llvm.ptr)
  func.func private @http_path_len(!llvm.ptr, i64) -> i64
  func.func private @http_resp_body(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @http_resp_release(!llvm.ptr)
  func.func private @http_test_routes() -> i64
  func.func private @http_test_pattern(!llvm.ptr, i64, i64)
  func.func private @http_call(i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  // Dispatches (proto, method, path) with content [body, body + blen) and
  // no HTTP/1.1 head into resp; returns the status.
  func.func private @disp(%resp: !llvm.ptr, %proto: i64, %method: i64, %path: !llvm.ptr, %plen: i64, %body: !llvm.ptr, %blen: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @http_req
    %req = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %proto, %req, @http_req::@proto : i64, !llvm.ptr
    layout.store %method, %req, @http_req::@method : i64, !llvm.ptr
    layout.store %path, %req, @http_req::@path : !llvm.ptr, !llvm.ptr
    layout.store %plen, %req, @http_req::@path_len : i64, !llvm.ptr
    layout.store %body, %req, @http_req::@body : !llvm.ptr, !llvm.ptr
    layout.store %blen, %req, @http_req::@body_len : i64, !llvm.ptr
    layout.store %null, %req, @http_req::@msg : !llvm.ptr, !llvm.ptr
    layout.store %null, %req, @http_req::@head : !llvm.ptr, !llvm.ptr
    func.call @http_dispatch(%req, %resp) : (!llvm.ptr, !llvm.ptr) -> ()
    %st = layout.load %resp, @http_resp::@status : !llvm.ptr -> i64
    return %st : i64
  }

  // HTTP/1.1 request without content: status == want; releases resp.
  func.func private @status_is(%acc: i64, %resp: !llvm.ptr, %method: i64, %path: !llvm.ptr, %plen: i64, %want: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @disp(%resp, %c1, %method, %path, %plen, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %r = func.call @t_expect_eq(%acc, %st, %want, %code) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // The first n body bytes from offset off equal want.
  func.func private @body_is(%resp: !llvm.ptr, %off: i64, %want: !llvm.ptr, %n: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %buf = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
    func.call @http_resp_body(%resp, %off, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %ok = func.call @t_memeq(%buf, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    return %ok : i1
  }

  func.func @test_http_route() -> i64 {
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
    %c15 = arith.constant 15 : i64
    %c200 = arith.constant 200 : i64
    %c250 = arith.constant 250 : i64
    %c400 = arith.constant 400 : i64
    %c404 = arith.constant 404 : i64
    %c405 = arith.constant 405 : i64
    %c501 = arith.constant 501 : i64
    %c1000 = arith.constant 1000 : i64
    %bmax = arith.constant 67108864 : i64
    %get = arith.constant 1 : i64
    %head = arith.constant 2 : i64
    %post = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %eexist = arith.constant -17 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @http_resp
    %resp = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // 1-2: registration; a second registration finds the routes.
    func.call @http_routes_init() : () -> ()
    func.call @http_routes_init() : () -> ()
    %t1 = func.call @http_test_routes() : () -> i64
    %a1 = func.call @t_expect_eq(%c0, %t1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %t2 = func.call @http_test_routes() : () -> i64
    %a2 = func.call @t_expect_eq(%a1, %t2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // 3-4: invalid and duplicate routes.
    %root = llvm.mlir.addressof @p_root : !llvm.ptr
    %h0 = work.fn_addr @disp
    %r3 = func.call @http_route_add(%c0, %root, %c1, %c0, %h0) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r3, %einval, %c3) : (i64, i64, i64, i64) -> i64
    %getbit = arith.shli %c1, %get : i64
    %r4 = func.call @http_route_add(%getbit, %root, %c1, %c0, %h0) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %a4 = func.call @t_expect_eq(%a3, %r4, %eexist, %c4) : (i64, i64, i64, i64) -> i64
    // 5: the path ends at '?'.
    %rq = llvm.mlir.addressof @p_rootq : !llvm.ptr
    %bq = llvm.mlir.addressof @p_bq : !llvm.ptr
    %l5a = func.call @http_path_len(%rq, %c5) : (!llvm.ptr, i64) -> i64
    %l5b = func.call @http_path_len(%bq, %c10) : (!llvm.ptr, i64) -> i64
    %e5a = arith.cmpi eq, %l5a, %c1 : i64
    %e5b = arith.cmpi eq, %l5b, %c8 : i64
    %e5 = arith.andi %e5a, %e5b : i1
    %a5 = func.call @t_expect(%a4, %e5, %c5) : (i64, i1, i64) -> i64
    // 6: GET / is the HTML status page; HEAD / too; POST / 405 Allow GET|HEAD.
    %s6 = func.call @disp(%resp, %c1, %get, %root, %c1, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ct6 = layout.load %resp, @http_resp::@ctype : !llvm.ptr -> i64
    %dt = llvm.mlir.addressof @s_doctype : !llvm.ptr
    %b6 = func.call @body_is(%resp, %c0, %dt, %c15) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %html = layout.constant @HTTP_CT_HTML
    %e6a = arith.cmpi eq, %s6, %c200 : i64
    %e6b = arith.cmpi eq, %ct6, %html : i64
    %e6c = arith.andi %e6a, %e6b : i1
    %e6 = arith.andi %e6c, %b6 : i1
    %a6 = func.call @t_expect(%a5, %e6, %c6) : (i64, i1, i64) -> i64
    %a7 = func.call @status_is(%a6, %resp, %head, %root, %c1, %c200, %c7) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %s8 = func.call @disp(%resp, %c1, %post, %root, %c1, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %al8 = layout.load %resp, @http_resp::@allow : !llvm.ptr -> i64
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %e8a = arith.cmpi eq, %s8, %c405 : i64
    %e8b = arith.cmpi eq, %al8, %c6 : i64
    %e8 = arith.andi %e8a, %e8b : i1
    %a8 = func.call @t_expect(%a7, %e8, %c8) : (i64, i1, i64) -> i64
    // 9: /bytes/1000 is 1000 generated bytes.
    %b1000 = llvm.mlir.addressof @p_b1000 : !llvm.ptr
    %s9 = func.call @disp(%resp, %c1, %get, %b1000, %c11, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l9 = layout.load %resp, @http_resp::@length : !llvm.ptr -> i64
    %ct9 = layout.load %resp, @http_resp::@ctype : !llvm.ptr -> i64
    %p250 = llvm.mlir.addressof @t_pat250 : !llvm.ptr
    %b9 = func.call @body_is(%resp, %c250, %p250, %c12) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %octet = layout.constant @HTTP_CT_OCTET
    %e9a = arith.cmpi eq, %s9, %c200 : i64
    %e9b = arith.cmpi eq, %l9, %c1000 : i64
    %e9c = arith.cmpi eq, %ct9, %octet : i64
    %e9d = arith.andi %e9a, %e9b : i1
    %e9e = arith.andi %e9d, %e9c : i1
    %e9 = arith.andi %e9e, %b9 : i1
    %a9 = func.call @t_expect(%a8, %e9, %c9) : (i64, i1, i64) -> i64
    // 10: the 64 MiB limit and leading zeros.
    %pbmax = llvm.mlir.addressof @p_bmax : !llvm.ptr
    %s10 = func.call @disp(%resp, %c1, %get, %pbmax, %c15, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l10 = layout.load %resp, @http_resp::@length : !llvm.ptr -> i64
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %pb007 = llvm.mlir.addressof @p_b007 : !llvm.ptr
    %s10b = func.call @disp(%resp, %c1, %head, %pb007, %c10, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l10b = layout.load %resp, @http_resp::@length : !llvm.ptr -> i64
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %e10a = arith.cmpi eq, %s10, %c200 : i64
    %e10b = arith.cmpi eq, %l10, %bmax : i64
    %e10c = arith.cmpi eq, %s10b, %c200 : i64
    %e10d = arith.cmpi eq, %l10b, %c7 : i64
    %e10x = arith.andi %e10a, %e10b : i1
    %e10y = arith.andi %e10c, %e10d : i1
    %e10 = arith.andi %e10x, %e10y : i1
    %a10 = func.call @t_expect(%a9, %e10, %c10) : (i64, i1, i64) -> i64
    // 11-15: 404s, the body the reason phrase.
    %pbover = llvm.mlir.addressof @p_bover : !llvm.ptr
    %pbnone = llvm.mlir.addressof @p_bnone : !llvm.ptr
    %pbbad = llvm.mlir.addressof @p_bbad : !llvm.ptr
    %pindex = llvm.mlir.addressof @p_index : !llvm.ptr
    %px = llvm.mlir.addressof @p_x : !llvm.ptr
    %a11 = func.call @status_is(%a10, %resp, %get, %pbover, %c15, %c404, %c11) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %a12 = func.call @status_is(%a11, %resp, %get, %pbnone, %c7, %c404, %c12) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %c13 = arith.constant 13 : i64
    %a13 = func.call @status_is(%a12, %resp, %get, %pbbad, %c10, %c404, %c13) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %c14 = arith.constant 14 : i64
    %a14 = func.call @status_is(%a13, %resp, %get, %px, %c1, %c404, %c14) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %s15 = func.call @disp(%resp, %c3, %get, %pindex, %c11, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l15 = layout.load %resp, @http_resp::@length : !llvm.ptr -> i64
    %nf = llvm.mlir.addressof @s_notfound : !llvm.ptr
    %b15 = func.call @body_is(%resp, %c0, %nf, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %e15a = arith.cmpi eq, %s15, %c404 : i64
    %e15b = arith.cmpi eq, %l15, %c9 : i64
    %e15c = arith.andi %e15a, %e15b : i1
    %e15 = arith.andi %e15c, %b15 : i1
    %a15 = func.call @t_expect(%a14, %e15, %c15) : (i64, i1, i64) -> i64
    // 16: POST /echo returns the content; 17: GET /echo 405 Allow POST;
    // 18: /echoes is another path.
    %pe = llvm.mlir.addressof @p_echo : !llvm.ptr
    %hello = llvm.mlir.addressof @s_hello : !llvm.ptr
    %s16 = func.call @disp(%resp, %c3, %post, %pe, %c5, %hello, %c5) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l16 = layout.load %resp, @http_resp::@length : !llvm.ptr -> i64
    %b16 = func.call @body_is(%resp, %c0, %hello, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %e16a = arith.cmpi eq, %s16, %c200 : i64
    %e16b = arith.cmpi eq, %l16, %c5 : i64
    %e16c = arith.andi %e16a, %e16b : i1
    %e16 = arith.andi %e16c, %b16 : i1
    %c16 = arith.constant 16 : i64
    %a16 = func.call @t_expect(%a15, %e16, %c16) : (i64, i1, i64) -> i64
    %s17 = func.call @disp(%resp, %c1, %get, %pe, %c5, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %al17 = layout.load %resp, @http_resp::@allow : !llvm.ptr -> i64
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %e17a = arith.cmpi eq, %s17, %c405 : i64
    %e17b = arith.cmpi eq, %al17, %c8 : i64
    %e17 = arith.andi %e17a, %e17b : i1
    %c17 = arith.constant 17 : i64
    %a17 = func.call @t_expect(%a16, %e17, %c17) : (i64, i1, i64) -> i64
    %pes = llvm.mlir.addressof @p_echoes : !llvm.ptr
    %c18 = arith.constant 18 : i64
    %a18 = func.call @status_is(%a17, %resp, %post, %pes, %c7, %c404, %c18) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    // 19: /ws over HTTP/3 is 501; 20: over HTTP/1.1 without the head 400;
    // 21: HEAD /ws 405 Allow GET.
    %pws = llvm.mlir.addressof @p_ws : !llvm.ptr
    %s19 = func.call @disp(%resp, %c3, %get, %pws, %c3, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %up19 = layout.load %resp, @http_resp::@upgrade : !llvm.ptr -> i64
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %e19a = arith.cmpi eq, %s19, %c501 : i64
    %e19b = arith.cmpi eq, %up19, %c0 : i64
    %e19 = arith.andi %e19a, %e19b : i1
    %c19 = arith.constant 19 : i64
    %a19 = func.call @t_expect(%a18, %e19, %c19) : (i64, i1, i64) -> i64
    %c20 = arith.constant 20 : i64
    %a20 = func.call @status_is(%a19, %resp, %get, %pws, %c3, %c400, %c20) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %s21 = func.call @disp(%resp, %c1, %head, %pws, %c3, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %al21 = layout.load %resp, @http_resp::@allow : !llvm.ptr -> i64
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %e21a = arith.cmpi eq, %s21, %c405 : i64
    %e21b = arith.cmpi eq, %al21, %c2 : i64
    %e21 = arith.andi %e21a, %e21b : i1
    %c21 = arith.constant 21 : i64
    %a21 = func.call @t_expect(%a20, %e21, %c21) : (i64, i1, i64) -> i64
    return %a21 : i64
  }

  func.func private @pat_is(%acc: i64, %off: i64, %n: i64, %want: !llvm.ptr, %code: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %buf = llvm.alloca %c1 x !llvm.array<32 x i8> : (i64) -> !llvm.ptr
    func.call @http_test_pattern(%buf, %off, %n) : (!llvm.ptr, i64, i64) -> ()
    %ok = func.call @t_memeq(%buf, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @test_http_pattern() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c250 = arith.constant 250 : i64
    %big = arith.constant 16777210 : i64
    %p0 = llvm.mlir.addressof @t_pat0 : !llvm.ptr
    %p250 = llvm.mlir.addressof @t_pat250 : !llvm.ptr
    %pbig = llvm.mlir.addressof @t_pat_big : !llvm.ptr
    %a1 = func.call @pat_is(%c0, %c0, %c8, %p0, %c1) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @pat_is(%a1, %c250, %c12, %p250, %c2) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    %a3 = func.call @pat_is(%a2, %big, %c12, %pbig, %c3) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    return %a3 : i64
  }

  func.func @test_http_call() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c1000 = arith.constant 1000 : i64
    %get = arith.constant 1 : i64
    %post = arith.constant 3 : i64
    %cap = arith.constant 65536 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @http_routes_init() : () -> ()
    %tr = func.call @http_test_routes() : () -> i64
    %eexist = arith.constant -17 : i64
    %t0 = arith.cmpi eq, %tr, %c0 : i64
    %t1 = arith.cmpi eq, %tr, %eexist : i64
    %tok = arith.ori %t0, %t1 : i1
    %a0 = func.call @t_expect(%c0, %tok, %c1) : (i64, i1, i64) -> i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %want = llvm.call @alloc(%c1000) : (i64) -> !llvm.ptr
    %root = llvm.mlir.addressof @p_root : !llvm.ptr
    %n1 = func.call @http_call(%get, %root, %c1, %null, %c0, %buf, %cap) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %pos = arith.cmpi sgt, %n1, %c15 : i64
    %c2 = arith.constant 2 : i64
    %a1 = func.call @t_expect(%a0, %pos, %c2) : (i64, i1, i64) -> i64
    %dt = llvm.mlir.addressof @s_doctype : !llvm.ptr
    %isdoc = func.call @t_memeq(%buf, %dt, %c15) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %isdoc, %c3) : (i64, i1, i64) -> i64
    %pb = llvm.mlir.addressof @p_b1000 : !llvm.ptr
    %n2 = func.call @http_call(%get, %pb, %c11, %null, %c0, %buf, %cap) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c4 = arith.constant 4 : i64
    %a3 = func.call @t_expect_eq(%a2, %n2, %c1000, %c4) : (i64, i64, i64, i64) -> i64
    func.call @http_test_pattern(%want, %c0, %c1000) : (!llvm.ptr, i64, i64) -> ()
    %same = func.call @t_memeq(%buf, %want, %c1000) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %same, %c5) : (i64, i1, i64) -> i64
    %pe = llvm.mlir.addressof @p_echo : !llvm.ptr
    %hello = llvm.mlir.addressof @s_hello : !llvm.ptr
    %n3 = func.call @http_call(%post, %pe, %c5, %hello, %c5, %buf, %cap) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c6 = arith.constant 6 : i64
    %a5 = func.call @t_expect_eq(%a4, %n3, %c5, %c6) : (i64, i64, i64, i64) -> i64
    %echoed = func.call @t_memeq(%buf, %hello, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c7 = arith.constant 7 : i64
    %a6 = func.call @t_expect(%a5, %echoed, %c7) : (i64, i1, i64) -> i64
    %pi = llvm.mlir.addressof @p_index : !llvm.ptr
    %n4 = func.call @http_call(%get, %pi, %c11, %null, %c0, %buf, %cap) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %m404 = arith.constant -404 : i64
    %c8 = arith.constant 8 : i64
    %a7 = func.call @t_expect_eq(%a6, %n4, %m404, %c8) : (i64, i64, i64, i64) -> i64
    %n5 = func.call @http_call(%post, %root, %c1, %null, %c0, %buf, %cap) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %m405 = arith.constant -405 : i64
    %c9 = arith.constant 9 : i64
    %a8 = func.call @t_expect_eq(%a7, %n5, %m405, %c9) : (i64, i64, i64, i64) -> i64
    %pw = llvm.mlir.addressof @p_ws : !llvm.ptr
    %n6 = func.call @http_call(%get, %pw, %c3, %null, %c0, %buf, %cap) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %m501 = arith.constant -501 : i64
    %c10 = arith.constant 10 : i64
    %a9 = func.call @t_expect_eq(%a8, %n6, %m501, %c10) : (i64, i64, i64, i64) -> i64
    %small = arith.constant 999 : i64
    %n7 = func.call @http_call(%get, %pb, %c11, %null, %c0, %buf, %small) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %emsg = arith.constant -90 : i64
    %c12 = arith.constant 12 : i64
    %a10 = func.call @t_expect_eq(%a9, %n7, %emsg, %c12) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    return %a10 : i64
  }
}
