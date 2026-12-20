// TLS 1.3 over a reliable byte stream (RFC 8446 §5): binds the handshake
// state machine (net/tls/hs_*.mlir) and record protection
// (net/tls/record.mlir) to a caller-supplied transport.
//
// Transport: send_fn(tctx, buf, len) -> bytes accepted (> 0) | -errno
//            recv_fn(tctx, buf, cap) -> bytes read, 0 at end of stream |
//                                       -errno
// Both may block (e.g. a TCP socket suspending in work.wait).  A
// non-blocking recv_fn may instead return -EAGAIN (-11) when no input is
// there yet: tls_handshake and tls_read then return -EAGAIN with their
// state intact (partial records stay buffered, the handshake is not
// restarted) and are simply called again once input has arrived; the
// connection does not fail.  send_fn must accept every byte (a server
// queues them, net/httpd.mlir).
//
//   tls_conn_new(cfg, tctx, send_fn, recv_fn) -> conn | null (no memory)
//   tls_conn_free(conn)                     wipes keys, frees buffers
//   tls_handshake(conn) -> 0 | error        runs the full handshake
//   tls_write(conn, buf, len) -> len | error; once the write key has
//       sealed 2^24 records it first sends a KeyUpdate (tls_key_update,
//       RFC 8446 section 5.5; not in QUIC mode, where it is rejected)
//   tls_read(conn, buf, cap) -> n > 0 | 0 (peer sent close_notify) | error
//       post-handshake NewSessionTicket and KeyUpdate are handled here
//   tls_read_view(conn, pp) -> n > 0 | 0 | error   as tls_read without
//       the copy: *pp receives a pointer to the n unread plaintext bytes
//       of the current application_data record, in place in the input
//       buffer where the record was decrypted; valid until the next
//       tls_read / tls_read_view / tls_handshake on conn
//   tls_read_consume(conn, n)               releases the first n of them
//   tls_key_update(conn, request_peer) -> 0 | error
//   tls_close(conn) -> 0 | error            sends close_notify
//   tls_conn_hs(conn) -> hs                 for tls_hs_suite/alpn/session...
// Errors are TLS_E(alert), TLS_E_PEER(alert) for a fatal alert received,
// X.509 path errors and -errno (record.mlir); -ECONNRESET (-104) when the
// stream ends without close_notify.  On a local protocol failure the
// matching fatal alert (tls_err_alert) is sent first; that send is
// best-effort because the failure being reported supersedes it, and no
// alert is attempted after a transport failure.  Every later call returns
// the same error.
//
// change_cipher_spec records holding the single byte 1 are discarded until
// the handshake completes (middlebox compatibility, §5); none are sent.
// Records are read through a 34 KiB buffer (two maximal ciphertexts),
// grown once to 8 maximal records (130 KiB) when a bulk record (>= 8 KiB)
// arrives after the handshake, and opened in place there (the AEAD
// decrypts over the ciphertext): the plaintext of the current record is
// the record's own bytes, which tls_read_view hands to the application as
// they are (spec §11.3: decrypt into a reusable buffer and pass native
// views of the decrypted data).  Receive batching (Linux kTLS RX): when
// the next record is needed, it is opened together with every complete
// record already buffered behind it (up to 8) as one
// tls_record_open_batch, whose AEAD work crypto/offload.mlir runs inline
// (multi-buffer), as parallel tasks or (out of place only, so never here)
// on the device by its cost model; the results are queued and delivered
// one record at a time in order.  A record failing authentication ends
// the delivery with bad_record_mac after the records before it.  Records
// opened ahead under a read key that a delivered record then replaced
// (KeyUpdate, the handshake's key changes; @rd_epoch counts read keys)
// failed under the old key without being written, so they are opened
// again from their own offset with the new key.  Measured: see
// crypto/offload.mlir (single-flow decrypt, serial vs batch).  Records are written through a
// 20 KiB buffer flushed after each handshake step and each tls_write.
// Data of more than one record is sealed in batches of up to 8 records
// (tls_record_seal_batch: one AEAD batch whose execution
// crypto/offload.mlir picks by its cost model: inline, parallel tasks or
// virtio-crypto); the output buffer then grows once to 8 maximal records
// (128.2 KiB) and a batch is completely sealed before it is sent.
// Costs: O(bytes) AEAD work; receive copies nothing beyond the transport's
// copy into the input buffer (tls_read: one more, into the caller's
// buffer); send one copy.
//
// State: @tls_conn (guest/layout/tls_conn.mlir): transport, the read and
// write record protection (@tls_aead, net/tls/record.mlir; tls_conn_free
// releases their AEAD contexts), levels, buffers and flags.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @tls_hs_new(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @tls_hs_free(!llvm.ptr)
  func.func private @tls_hs_start(!llvm.ptr) -> i64
  func.func private @tls_hs_input(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_done(!llvm.ptr) -> i64
  func.func private @tls_hs_key_update(!llvm.ptr, i64) -> i64
  func.func private @tls_aead_init(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls_aead_clear(!llvm.ptr)
  func.func private @tls_record_seal(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls_record_seal_batch(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls_record_open_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_record_hdr_len(!llvm.ptr) -> i64
  func.func private @tls_err_alert(i64) -> i64

  func.func private @te(%alert: i64) -> i64 {
    %m256 = arith.constant -256 : i64
    %e = arith.subi %m256, %alert : i64
    return %e : i64
  }

  //===-- transport and buffers ----------------------------------------===//

  func.func private @tfail(%c: !llvm.ptr, %e: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %c, @tls_conn::@tfailed : i64, !llvm.ptr
    return %e : i64
  }

  // Sends the whole output buffer.
  func.func private @flush(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %tctx = layout.load %c, @tls_conn::@tctx : !llvm.ptr -> !llvm.ptr
    %fp = layout.load %c, @tls_conn::@send_fn : !llvm.ptr -> !llvm.ptr
    %buf = layout.load %c, @tls_conn::@outbuf : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @tls_conn::@out_len : !llvm.ptr -> i64
    cf.br ^loop(%c0 : i64)
  ^loop(%off: i64):
    %done = arith.cmpi uge, %off, %n : i64
    cf.cond_br %done, ^ok, ^send
  ^send:
    %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %left = arith.subi %n, %off : i64
    %r = llvm.call %fp(%tctx, %p, %left) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %neg, ^err(%r : i64), ^progress
  ^progress:
    %zero = arith.cmpi eq, %r, %c0 : i64
    %next = arith.addi %off, %r : i64
    cf.cond_br %zero, ^err(%eio : i64), ^loop(%next : i64)
  ^ok:
    layout.store %c0, %c, @tls_conn::@out_len : i64, !llvm.ptr
    return %c0 : i64
  ^err(%e: i64):
    layout.store %c0, %c, @tls_conn::@out_len : i64, !llvm.ptr
    %f = func.call @tfail(%c, %e) : (!llvm.ptr, i64) -> i64
    return %f : i64
  }

  // Seals one record of (type, p, n <= 2^14) into the output buffer,
  // flushing first when it would not fit.
  func.func private @put_record(%c: !llvm.ptr, %type: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %cap = layout.load %c, @tls_conn::@out_cap : !llvm.ptr -> i64
    %len = layout.load %c, @tls_conn::@out_len : !llvm.ptr -> i64
    %need0 = arith.addi %len, %n : i64
    %need = arith.addi %need0, %c32 : i64
    %full = arith.cmpi ugt, %need, %cap : i64
    cf.cond_br %full, ^flush, ^seal
  ^flush:
    %fr = func.call @flush(%c) : (!llvm.ptr) -> i64
    %fbad = arith.cmpi ne, %fr, %c0 : i64
    cf.cond_br %fbad, ^ret(%fr : i64), ^seal
  ^seal:
    %l2 = layout.load %c, @tls_conn::@out_len : !llvm.ptr -> i64
    %buf = layout.load %c, @tls_conn::@outbuf : !llvm.ptr -> !llvm.ptr
    %dst = llvm.getelementptr %buf[%l2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %wr = layout.addr %c, @tls_conn::@wr : !llvm.ptr
    %r = func.call @tls_record_seal(%wr, %type, %p, %n, %dst) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %rbad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %rbad, ^ret(%r : i64), ^grow
  ^grow:
    %nl = arith.addi %l2, %r : i64
    layout.store %nl, %c, @tls_conn::@out_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Seals up to 8 records of (type, p, n) as one batch into the output
  // buffer, flushing what it holds first and growing it to 8 maximal
  // records when the batch would not fit.
  func.func private @put_batch(%c: !llvm.ptr, %type: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c22 = arith.constant 22 : i64
    %rec = arith.constant 16384 : i64
    %grown = arith.constant 131248 : i64
    %enomem = arith.constant -12 : i64
    %nr0 = arith.addi %n, %rec : i64
    %nr1 = arith.subi %nr0, %c1 : i64
    %nrec = arith.divui %nr1, %rec : i64
    %ov = arith.muli %nrec, %c22 : i64
    %need = arith.addi %n, %ov : i64
    %len = layout.load %c, @tls_conn::@out_len : !llvm.ptr -> i64
    %cap = layout.load %c, @tls_conn::@out_cap : !llvm.ptr -> i64
    %end = arith.addi %len, %need : i64
    %full = arith.cmpi ugt, %end, %cap : i64
    %some = arith.cmpi ne, %len, %c0 : i64
    %fl = arith.andi %full, %some : i1
    cf.cond_br %fl, ^flush, ^room
  ^flush:
    %fr = func.call @flush(%c) : (!llvm.ptr) -> i64
    %fbad = arith.cmpi ne, %fr, %c0 : i64
    cf.cond_br %fbad, ^ret(%fr : i64), ^room
  ^room:
    %small = arith.cmpi ugt, %need, %cap : i64
    cf.cond_br %small, ^grow, ^seal
  ^grow:
    %nb = llvm.call @alloc(%grown) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %nb, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%enomem : i64), ^swap
  ^swap:
    %ob = layout.load %c, @tls_conn::@outbuf : !llvm.ptr -> !llvm.ptr
    llvm.call @ct_wipe(%ob, %cap) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%ob) : (!llvm.ptr) -> ()
    layout.store %nb, %c, @tls_conn::@outbuf : !llvm.ptr, !llvm.ptr
    layout.store %grown, %c, @tls_conn::@out_cap : i64, !llvm.ptr
    cf.br ^seal
  ^seal:
    %l2 = layout.load %c, @tls_conn::@out_len : !llvm.ptr -> i64
    %buf = layout.load %c, @tls_conn::@outbuf : !llvm.ptr -> !llvm.ptr
    %dst = llvm.getelementptr %buf[%l2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %wr = layout.addr %c, @tls_conn::@wr : !llvm.ptr
    %r = func.call @tls_record_seal_batch(%wr, %type, %p, %n, %dst) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %rbad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %rbad, ^ret(%r : i64), ^added
  ^added:
    %nl = arith.addi %l2, %r : i64
    layout.store %nl, %c, @tls_conn::@out_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Splits (type, p, n) into records of at most 2^14 bytes: one record
  // directly, more in batches of up to 8.
  func.func private @put_data(%c: !llvm.ptr, %type: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %max = arith.constant 16384 : i64
    %batch = arith.constant 131072 : i64
    %one = arith.cmpi ule, %n, %max : i64
    cf.cond_br %one, ^single, ^loop(%c0 : i64)
  ^single:
    %r1 = func.call @put_record(%c, %type, %p, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r1 : i64)
  ^loop(%off: i64):
    %done = arith.cmpi uge, %off, %n : i64
    cf.cond_br %done, ^ret(%c0 : i64), ^some
  ^some:
    %left = arith.subi %n, %off : i64
    %k = arith.minui %left, %batch : i64
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = func.call @put_batch(%c, %type, %q, %k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    %next = arith.addi %off, %k : i64
    cf.cond_br %bad, ^ret(%r : i64), ^loop(%next : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  //===-- handshake callbacks -------------------------------------------===//

  func.func private @conn_secret(%c: !llvm.ptr, %level: i64, %dir: i64, %suite: i64, %secret: !llvm.ptr, %hl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %rd = layout.addr %c, @tls_conn::@rd : !llvm.ptr
    %wr = layout.addr %c, @tls_conn::@wr : !llvm.ptr
    %isread = arith.cmpi eq, %dir, %c0 : i64
    %a = llvm.select %isread, %rd, %wr : i1, !llvm.ptr
    %rl = layout.addr %c, @tls_conn::@rd_level : !llvm.ptr
    %wl = layout.addr %c, @tls_conn::@wr_level : !llvm.ptr
    %lp = llvm.select %isread, %rl, %wl : i1, !llvm.ptr
    llvm.store %level, %lp : i64, !llvm.ptr
    // A new read key: records opened ahead under the old one are opened
    // again (next_record).
    scf.if %isread {
      %c1 = arith.constant 1 : i64
      %ep = layout.load %c, @tls_conn::@rd_epoch : !llvm.ptr -> i64
      %ep1 = arith.addi %ep, %c1 : i64
      layout.store %ep1, %c, @tls_conn::@rd_epoch : i64, !llvm.ptr
    }
    %r = func.call @tls_aead_init(%a, %suite, %secret) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func private @conn_emit(%c: !llvm.ptr, %level: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c22 = arith.constant 22 : i64
    %a80 = arith.constant 80 : i64
    %eint = func.call @te(%a80) : (i64) -> i64
    %wl = layout.load %c, @tls_conn::@wr_level : !llvm.ptr -> i64
    %match = arith.cmpi eq, %wl, %level : i64
    cf.cond_br %match, ^put, ^bad
  ^bad:
    return %eint : i64
  ^put:
    %r = func.call @put_data(%c, %c22, %p, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  //===-- connection ----------------------------------------------------===//

  func.func @tls_conn_new(%cfg: !llvm.ptr, %tctx: !llvm.ptr, %send: !llvm.ptr, %recv: !llvm.ptr) -> !llvm.ptr {
    %size = layout.size @tls_conn
    %inb = arith.constant 34816 : i64
    %outb = arith.constant 20480 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %nullz1 = llvm.mlir.zero : !llvm.ptr
    %cn = llvm.icmp "eq" %c, %nullz1 : !llvm.ptr
    cf.cond_br %cn, ^ret(%null : !llvm.ptr), ^bufs
  ^bufs:
    %ib = llvm.call @alloc(%inb) : (i64) -> !llvm.ptr
    %ob = llvm.call @alloc(%outb) : (i64) -> !llvm.ptr
    layout.store %ib, %c, @tls_conn::@inbuf : !llvm.ptr, !llvm.ptr
    layout.store %ob, %c, @tls_conn::@outbuf : !llvm.ptr, !llvm.ptr
    layout.store %outb, %c, @tls_conn::@out_cap : i64, !llvm.ptr
    layout.store %inb, %c, @tls_conn::@in_cap : i64, !llvm.ptr
    layout.store %cfg, %c, @tls_conn::@cfg : !llvm.ptr, !llvm.ptr
    layout.store %tctx, %c, @tls_conn::@tctx : !llvm.ptr, !llvm.ptr
    layout.store %send, %c, @tls_conn::@send_fn : !llvm.ptr, !llvm.ptr
    layout.store %recv, %c, @tls_conn::@recv_fn : !llvm.ptr, !llvm.ptr
    %sp = work.fn_addr @conn_secret
    %ep = work.fn_addr @conn_emit
    %hs = func.call @tls_hs_new(%cfg, %c, %sp, %ep) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    layout.store %hs, %c, @tls_conn::@hs : !llvm.ptr, !llvm.ptr
    %nullz2 = llvm.mlir.zero : !llvm.ptr
    %n1 = llvm.icmp "eq" %ib, %nullz2 : !llvm.ptr
    %nullz3 = llvm.mlir.zero : !llvm.ptr
    %n2 = llvm.icmp "eq" %ob, %nullz3 : !llvm.ptr
    %nullz5 = llvm.mlir.zero : !llvm.ptr
    %n4 = llvm.icmp "eq" %hs, %nullz5 : !llvm.ptr
    %a = arith.ori %n1, %n2 : i1
    %any = arith.ori %a, %n4 : i1
    cf.cond_br %any, ^undo, ^ret(%c : !llvm.ptr)
  ^undo:
    func.call @tls_conn_free(%c) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%v: !llvm.ptr):
    return %v : !llvm.ptr
  }

  func.func @tls_conn_free(%c: !llvm.ptr) {
    %size = layout.size @tls_conn
    %inb = layout.load %c, @tls_conn::@in_cap : !llvm.ptr -> i64
    %outb = layout.load %c, @tls_conn::@out_cap : !llvm.ptr -> i64
    %hs = layout.load %c, @tls_conn::@hs : !llvm.ptr -> !llvm.ptr
    %nullz6 = llvm.mlir.zero : !llvm.ptr
    %nh = llvm.icmp "eq" %hs, %nullz6 : !llvm.ptr
    scf.if %nh {
    } else {
      func.call @tls_hs_free(%hs) : (!llvm.ptr) -> ()
    }
    %ib = layout.load %c, @tls_conn::@inbuf : !llvm.ptr -> !llvm.ptr
    %ob = layout.load %c, @tls_conn::@outbuf : !llvm.ptr -> !llvm.ptr
    %nullz7 = llvm.mlir.zero : !llvm.ptr
    %ni = llvm.icmp "eq" %ib, %nullz7 : !llvm.ptr
    %nullz8 = llvm.mlir.zero : !llvm.ptr
    %no = llvm.icmp "eq" %ob, %nullz8 : !llvm.ptr
    scf.if %ni {
    } else {
      llvm.call @ct_wipe(%ib, %inb) : (!llvm.ptr, i64) -> ()
      llvm.call @free(%ib) : (!llvm.ptr) -> ()
    }
    scf.if %no {
    } else {
      llvm.call @ct_wipe(%ob, %outb) : (!llvm.ptr, i64) -> ()
      llvm.call @free(%ob) : (!llvm.ptr) -> ()
    }
    %rd = layout.addr %c, @tls_conn::@rd : !llvm.ptr
    %wr = layout.addr %c, @tls_conn::@wr : !llvm.ptr
    func.call @tls_aead_clear(%rd) : (!llvm.ptr) -> ()
    func.call @tls_aead_clear(%wr) : (!llvm.ptr) -> ()
    llvm.call @ct_wipe(%c, %size) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return
  }

  func.func @tls_conn_hs(%c: !llvm.ptr) -> !llvm.ptr {
    %hs = layout.load %c, @tls_conn::@hs : !llvm.ptr -> !llvm.ptr
    return %hs : !llvm.ptr
  }

  // Records the first fatal error; for local protocol failures the
  // matching alert goes out first (best-effort, see header).
  func.func private @fatal(%c: !llvm.ptr, %e: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c21 = arith.constant 21 : i64
    %m768 = arith.constant -768 : i64
    %m1023 = arith.constant -1023 : i64
    %old = layout.load %c, @tls_conn::@error : !llvm.ptr -> i64
    %had = arith.cmpi ne, %old, %c0 : i64
    cf.cond_br %had, ^ret(%old : i64), ^record
  ^record:
    layout.store %e, %c, @tls_conn::@error : i64, !llvm.ptr
    %tf = layout.load %c, @tls_conn::@tfailed : !llvm.ptr -> i64
    %transport = arith.cmpi ne, %tf, %c0 : i64
    %pl = arith.cmpi sle, %e, %m768 : i64
    %pg = arith.cmpi sge, %e, %m1023 : i64
    %peer = arith.andi %pl, %pg : i1
    %skip = arith.ori %transport, %peer : i1
    cf.cond_br %skip, ^ret(%e : i64), ^alert
  ^alert:
    %desc = func.call @tls_err_alert(%e) : (i64) -> i64
    %a = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    %fatal = arith.constant 2 : i8
    llvm.store %fatal, %a : i8, !llvm.ptr
    %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %d8 = arith.trunci %desc : i64 to i8
    llvm.store %d8, %a1 : i8, !llvm.ptr
    %pr = func.call @put_record(%c, %c21, %a, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %pr, %c0 : i64
    scf.if %ok {
      %f = func.call @flush(%c) : (!llvm.ptr) -> i64
    }
    cf.br ^ret(%e : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Reads until in[start, end) holds at least `want` bytes.
  func.func private @fill(%c: !llvm.ptr, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cap = layout.load %c, @tls_conn::@in_cap : !llvm.ptr -> i64
    %econn = arith.constant -104 : i64
    %buf = layout.load %c, @tls_conn::@inbuf : !llvm.ptr -> !llvm.ptr
    cf.br ^check
  ^check:
    %s = layout.load %c, @tls_conn::@in_start : !llvm.ptr -> i64
    %e = layout.load %c, @tls_conn::@in_end : !llvm.ptr -> i64
    %have = arith.subi %e, %s : i64
    %enough = arith.cmpi uge, %have, %want : i64
    cf.cond_br %enough, ^ret(%c0 : i64), ^space
  ^space:
    %room = arith.subi %cap, %e : i64
    %tail = arith.addi %s, %want : i64
    %nofit = arith.cmpi ugt, %tail, %cap : i64
    cf.cond_br %nofit, ^compact(%have : i64), ^recv(%e, %room : i64, i64)
  ^compact(%h: i64):
    %src = llvm.getelementptr %buf[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memmove(%buf, %src, %h) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %c0, %c, @tls_conn::@in_start : i64, !llvm.ptr
    layout.store %h, %c, @tls_conn::@in_end : i64, !llvm.ptr
    %room2 = arith.subi %cap, %h : i64
    cf.br ^recv(%h, %room2 : i64, i64)
  ^recv(%end: i64, %space: i64):
    %tctx = layout.load %c, @tls_conn::@tctx : !llvm.ptr -> !llvm.ptr
    %fp = layout.load %c, @tls_conn::@recv_fn : !llvm.ptr -> !llvm.ptr
    %dst = llvm.getelementptr %buf[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = llvm.call %fp(%tctx, %dst, %space) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> i64
    %neg = arith.cmpi slt, %n, %c0 : i64
    %eagain = arith.constant -11 : i64
    %again = arith.cmpi eq, %n, %eagain : i64
    cf.cond_br %again, ^ret(%n : i64), ^neg
  ^neg:
    cf.cond_br %neg, ^tfail(%n : i64), ^eof
  ^eof:
    %zero = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %zero, ^tfail(%econn : i64), ^more
  ^more:
    %ne = arith.addi %end, %n : i64
    layout.store %ne, %c, @tls_conn::@in_end : i64, !llvm.ptr
    cf.br ^check
  ^tfail(%err: i64):
    %f = func.call @tfail(%c, %err) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%f : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Grows the input buffer once to TLS_BATCH_RECORDS maximal records,
  // keeping the unread bytes [in_start, in_end) (moved to its start).
  // 0 | -ENOMEM.
  func.func private @grow_in(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %maxrec = layout.constant @TLS_BATCH_RECORDS
    %reclen = arith.constant 16645 : i64
    %big = arith.muli %maxrec, %reclen : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nb = llvm.call @alloc(%big) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %nb, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%enomem : i64), ^move
  ^move:
    %ob = layout.load %c, @tls_conn::@inbuf : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %c, @tls_conn::@in_cap : !llvm.ptr -> i64
    %s = layout.load %c, @tls_conn::@in_start : !llvm.ptr -> i64
    %e = layout.load %c, @tls_conn::@in_end : !llvm.ptr -> i64
    %h = arith.subi %e, %s : i64
    %src = llvm.getelementptr %ob[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%nb, %src, %h) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @ct_wipe(%ob, %cap) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%ob) : (!llvm.ptr) -> ()
    layout.store %nb, %c, @tls_conn::@inbuf : !llvm.ptr, !llvm.ptr
    layout.store %big, %c, @tls_conn::@in_cap : i64, !llvm.ptr
    layout.store %c0, %c, @tls_conn::@in_start : i64, !llvm.ptr
    layout.store %h, %c, @tls_conn::@in_end : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Opens the record at in_start (complete, not change_cipher_spec)
  // together with every further complete record already buffered behind
  // it (up to TLS_BATCH_RECORDS, protected records only, stopping at a
  // change_cipher_spec or an invalid header) as one batch, in place, and
  // queues their results for next_record.
  func.func private @open_batch(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c20 = arith.constant 20 : i64
    %maxrec = layout.constant @TLS_BATCH_RECORDS
    %buf = layout.load %c, @tls_conn::@inbuf : !llvm.ptr -> !llvm.ptr
    %s = layout.load %c, @tls_conn::@in_start : !llvm.ptr -> i64
    %e = layout.load %c, @tls_conn::@in_end : !llvm.ptr -> i64
    %rd = layout.addr %c, @tls_conn::@rd : !llvm.ptr
    %suite = layout.load %rd, @tls_aead::@suite : !llvm.ptr -> i64
    %prot = arith.cmpi ne, %suite, %c0 : i64
    %limit = arith.select %prot, %maxrec, %c1 : i64
    %recs = llvm.alloca %maxrec x !llvm.ptr : (i64) -> !llvm.ptr
    %lens = llvm.alloca %maxrec x i64 : (i64) -> !llvm.ptr
    %types = llvm.alloca %maxrec x i64 : (i64) -> !llvm.ptr
    // The first record is complete (fill); then whole buffered ones.
    %r:2 = scf.while (%k = %c0, %p = %s) : (i64, i64) -> (i64, i64) {
      %room = arith.cmpi ult, %k, %limit : i64
      %hdr = arith.addi %p, %c5 : i64
      %hashdr = arith.cmpi ule, %hdr, %e : i64
      %look = arith.andi %room, %hashdr : i1
      %next = scf.if %look -> (i64) {
        %rec = llvm.getelementptr %buf[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %plen = func.call @tls_record_hdr_len(%rec) : (!llvm.ptr) -> i64
        %tb = llvm.load %rec : !llvm.ptr -> i8
        %t = arith.extui %tb : i8 to i64
        %ccs = arith.cmpi eq, %t, %c20 : i64
        %first = arith.cmpi eq, %k, %c0 : i64
        %hok = arith.cmpi sge, %plen, %c0 : i64
        %end = arith.addi %hdr, %plen : i64
        %whole = arith.cmpi ule, %end, %e : i64
        %ok0 = arith.andi %hok, %whole : i1
        %t1 = arith.constant true
        %nccs = arith.xori %ccs, %t1 : i1
        %ok1 = arith.andi %ok0, %nccs : i1
        // The first record always goes in (its header was checked by the
        // caller; an error comes back as its result).
        %ok = arith.ori %ok1, %first : i1
        %m1 = arith.constant -1 : i64
        %take = arith.select %hok, %end, %e : i64
        %n = arith.select %ok, %take, %m1 : i64
        scf.if %ok {
          %rp = llvm.getelementptr %recs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %rec, %rp : !llvm.ptr, !llvm.ptr
        }
        scf.yield %n : i64
      } else {
        %m1 = arith.constant -1 : i64
        scf.yield %m1 : i64
      }
      %go = arith.cmpi sge, %next, %c0 : i64
      %k1 = arith.addi %k, %c1 : i64
      %kk = arith.select %go, %k1, %k : i64
      %pp = arith.select %go, %next, %p : i64
      scf.condition(%go) %kk, %pp : i64, i64
    } do {
    ^bb0(%k: i64, %p: i64):
      scf.yield %k, %p : i64, i64
    }
    %n = func.call @tls_record_open_batch(%rd, %recs, %r#0, %lens, %types) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    // Queue the results up to the first failure (later records are read
    // again only if the key changes before it, see next_record).
    %f1 = arith.addi %n, %c1 : i64
    %q = arith.minui %f1, %r#0 : i64
    scf.for %i = %c0 to %q step %c1 : i64 {
      %rp = llvm.getelementptr %recs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %rec = llvm.load %rp : !llvm.ptr -> !llvm.ptr
      %ri = llvm.ptrtoint %rec : !llvm.ptr to i64
      %bi = llvm.ptrtoint %buf : !llvm.ptr to i64
      %off = arith.subi %ri, %bi : i64
      %ptoff = arith.addi %off, %c5 : i64
      %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %l = llvm.load %lp : !llvm.ptr -> i64
      %tp = llvm.getelementptr %types[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %t = llvm.load %tp : !llvm.ptr -> i64
      layout.store %ptoff, %c, @tls_conn::@rq_off[%i] : i64, !llvm.ptr
      layout.store %l, %c, @tls_conn::@rq_len[%i] : i64, !llvm.ptr
      layout.store %t, %c, @tls_conn::@rq_type[%i] : i64, !llvm.ptr
      layout.store %off, %c, @tls_conn::@rq_rec[%i] : i64, !llvm.ptr
    }
    %ep = layout.load %c, @tls_conn::@rd_epoch : !llvm.ptr -> i64
    layout.store %ep, %c, @tls_conn::@rq_epoch : i64, !llvm.ptr
    layout.store %c0, %c, @tls_conn::@rq_head : i64, !llvm.ptr
    layout.store %q, %c, @tls_conn::@rq_n : i64, !llvm.ptr
    layout.store %r#1, %c, @tls_conn::@in_start : i64, !llvm.ptr
    return
  }

  // The next record in order, opened in place: its plaintext replaces the
  // ciphertext in the input buffer, at offset pt_off.  Returns the
  // plaintext length and stores the content type.  Records come from the
  // queue of the last batch (open_batch); an empty queue reads the next
  // record (its arrival is waited for) and opens it with whatever whole
  // records the input buffer already holds behind it.  A queued record
  // opened under a read key that has since been replaced (KeyUpdate,
  // handshake key changes) is read again from its own offset with the
  // current key, together with the ones behind it.  CCS records are
  // skipped.
  func.func private @next_record(%c: !llvm.ptr, %typeout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %bulk = arith.constant 8192 : i64
    %a10 = arith.constant 10 : i64
    %eunexp = func.call @te(%a10) : (i64) -> i64
    cf.br ^top
  ^top:
    %h = layout.load %c, @tls_conn::@rq_head : !llvm.ptr -> i64
    %qn = layout.load %c, @tls_conn::@rq_n : !llvm.ptr -> i64
    %queued = arith.cmpi ult, %h, %qn : i64
    cf.cond_br %queued, ^pop(%h : i64), ^read
  ^pop(%i: i64):
    %qe = layout.load %c, @tls_conn::@rq_epoch : !llvm.ptr -> i64
    %re = layout.load %c, @tls_conn::@rd_epoch : !llvm.ptr -> i64
    %stale = arith.cmpi ne, %qe, %re : i64
    cf.cond_br %stale, ^rewind(%i : i64), ^deliver(%i : i64)
  ^rewind(%ri: i64):
    %roff = layout.load %c, @tls_conn::@rq_rec[%ri] : !llvm.ptr -> i64
    layout.store %roff, %c, @tls_conn::@in_start : i64, !llvm.ptr
    layout.store %c0, %c, @tls_conn::@rq_head : i64, !llvm.ptr
    layout.store %c0, %c, @tls_conn::@rq_n : i64, !llvm.ptr
    cf.br ^read
  ^deliver(%di: i64):
    %n = layout.load %c, @tls_conn::@rq_len[%di] : !llvm.ptr -> i64
    %t = layout.load %c, @tls_conn::@rq_type[%di] : !llvm.ptr -> i64
    %po = layout.load %c, @tls_conn::@rq_off[%di] : !llvm.ptr -> i64
    %h1 = arith.addi %di, %c1 : i64
    layout.store %h1, %c, @tls_conn::@rq_head : i64, !llvm.ptr
    layout.store %po, %c, @tls_conn::@pt_off : i64, !llvm.ptr
    llvm.store %t, %typeout : i64, !llvm.ptr
    %nbad = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %nbad, ^ret(%n : i64), ^types
  ^types:
    %ta = arith.cmpi eq, %t, %c21 : i64
    %th = arith.cmpi eq, %t, %c22 : i64
    %td = arith.cmpi eq, %t, %c23 : i64
    %k0 = arith.ori %ta, %th : i1
    %known = arith.ori %k0, %td : i1
    cf.cond_br %known, ^ret(%n : i64), ^ret(%eunexp : i64)
  ^read:
    %f1 = func.call @fill(%c, %c5) : (!llvm.ptr, i64) -> i64
    %f1bad = arith.cmpi ne, %f1, %c0 : i64
    cf.cond_br %f1bad, ^ret(%f1 : i64), ^hdr
  ^hdr:
    %buf = layout.load %c, @tls_conn::@inbuf : !llvm.ptr -> !llvm.ptr
    %s = layout.load %c, @tls_conn::@in_start : !llvm.ptr -> i64
    %rec = llvm.getelementptr %buf[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %plen = func.call @tls_record_hdr_len(%rec) : (!llvm.ptr) -> i64
    %hbad = arith.cmpi slt, %plen, %c0 : i64
    cf.cond_br %hbad, ^ret(%plen : i64), ^size
  ^size:
    // A bulk application-data flow gets room for a whole batch.
    %hs0 = func.call @tls_conn_hs(%c) : (!llvm.ptr) -> !llvm.ptr
    %hsd = func.call @tls_hs_done(%hs0) : (!llvm.ptr) -> i64
    %up = arith.cmpi ne, %hsd, %c0 : i64
    %large = arith.cmpi uge, %plen, %bulk : i64
    %cap = layout.load %c, @tls_conn::@in_cap : !llvm.ptr -> i64
    %c34k = arith.constant 34816 : i64
    %small = arith.cmpi eq, %cap, %c34k : i64
    %g0 = arith.andi %up, %large : i1
    %g = arith.andi %g0, %small : i1
    cf.cond_br %g, ^grow, ^body
  ^grow:
    %gr = func.call @grow_in(%c) : (!llvm.ptr) -> i64
    %gbad = arith.cmpi ne, %gr, %c0 : i64
    cf.cond_br %gbad, ^ret(%gr : i64), ^body
  ^body:
    %total = arith.addi %plen, %c5 : i64
    %f2 = func.call @fill(%c, %total) : (!llvm.ptr, i64) -> i64
    %f2bad = arith.cmpi ne, %f2, %c0 : i64
    cf.cond_br %f2bad, ^ret(%f2 : i64), ^classify
  ^classify:
    %buf2 = layout.load %c, @tls_conn::@inbuf : !llvm.ptr -> !llvm.ptr
    %s2 = layout.load %c, @tls_conn::@in_start : !llvm.ptr -> i64
    %rec2 = llvm.getelementptr %buf2[%s2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb1b = llvm.load %rec2 : !llvm.ptr -> i8
    %type = arith.extui %lb1b : i8 to i64
    %isccs = arith.cmpi eq, %type, %c20 : i64
    cf.cond_br %isccs, ^ccs, ^open
  ^ccs:
    %next = arith.addi %s2, %total : i64
    layout.store %next, %c, @tls_conn::@in_start : i64, !llvm.ptr
    %hs = func.call @tls_conn_hs(%c) : (!llvm.ptr) -> !llvm.ptr
    %done = func.call @tls_hs_done(%hs) : (!llvm.ptr) -> i64
    %lb2 = llvm.getelementptr %rec2[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb2b = llvm.load %lb2 : !llvm.ptr -> i8
    %b = arith.extui %lb2b : i8 to i64
    %one = arith.cmpi eq, %plen, %c1 : i64
    %val = arith.cmpi eq, %b, %c1 : i64
    %during = arith.cmpi eq, %done, %c0 : i64
    %ok0 = arith.andi %one, %val : i1
    %ok = arith.andi %ok0, %during : i1
    cf.cond_br %ok, ^top, ^ret(%eunexp : i64)
  ^open:
    func.call @open_batch(%c) : (!llvm.ptr) -> ()
    cf.br ^top
  ^ret(%v: i64):
    return %v : i64
  }

  // The plaintext of the last record opened (in the input buffer).
  func.func private @plaintext(%c: !llvm.ptr) -> !llvm.ptr {
    %buf = layout.load %c, @tls_conn::@inbuf : !llvm.ptr -> !llvm.ptr
    %off = layout.load %c, @tls_conn::@pt_off : !llvm.ptr -> i64
    %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Handles one non-application record: alert or handshake bytes.
  // Returns 0, 1 when the peer closed, or an error.
  func.func private @control(%c: !llvm.ptr, %type: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c21 = arith.constant 21 : i64
    %m768 = arith.constant -768 : i64
    %a10 = arith.constant 10 : i64
    %a50 = arith.constant 50 : i64
    %eunexp = func.call @te(%a10) : (i64) -> i64
    %edec = func.call @te(%a50) : (i64) -> i64
    %pb = func.call @plaintext(%c) : (!llvm.ptr) -> !llvm.ptr
    %isalert = arith.cmpi eq, %type, %c21 : i64
    cf.cond_br %isalert, ^alert, ^handshake
  ^alert:
    %two = arith.cmpi eq, %n, %c2 : i64
    cf.cond_br %two, ^desc, ^ret(%edec : i64)
  ^desc:
    %lb3 = llvm.getelementptr %pb[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb3b = llvm.load %lb3 : !llvm.ptr -> i8
    %d = arith.extui %lb3b : i8 to i64
    %close = arith.cmpi eq, %d, %c0 : i64
    cf.cond_br %close, ^closed, ^peerfatal
  ^closed:
    layout.store %c1, %c, @tls_conn::@peer_closed : i64, !llvm.ptr
    cf.br ^ret(%c1 : i64)
  ^peerfatal:
    %pe = arith.subi %m768, %d : i64
    cf.br ^ret(%pe : i64)
  ^handshake:
    %empty = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %empty, ^ret(%eunexp : i64), ^feed
  ^feed:
    %hs = func.call @tls_conn_hs(%c) : (!llvm.ptr) -> !llvm.ptr
    %lvl = layout.load %c, @tls_conn::@rd_level : !llvm.ptr -> i64
    %r = func.call @tls_hs_input(%hs, %lvl, %pb, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rbad, ^ret(%r : i64), ^flush
  ^flush:
    %f = func.call @flush(%c) : (!llvm.ptr) -> i64
    cf.br ^ret(%f : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @tls_handshake(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c23 = arith.constant 23 : i64
    %econn = arith.constant -104 : i64
    %a10 = arith.constant 10 : i64
    %eunexp = func.call @te(%a10) : (i64) -> i64
    %old = layout.load %c, @tls_conn::@error : !llvm.ptr -> i64
    %had = arith.cmpi ne, %old, %c0 : i64
    cf.cond_br %had, ^ret(%old : i64), ^start
  ^start:
    %hs = func.call @tls_conn_hs(%c) : (!llvm.ptr) -> !llvm.ptr
    // A handshake resumed after -EAGAIN is not started again.
    %st = layout.load %c, @tls_conn::@started : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %st, %c0 : i64
    cf.cond_br %fresh, ^begin, ^loop
  ^begin:
    layout.store %c1, %c, @tls_conn::@started : i64, !llvm.ptr
    %r0 = func.call @tls_hs_start(%hs) : (!llvm.ptr) -> i64
    %r0bad = arith.cmpi ne, %r0, %c0 : i64
    cf.cond_br %r0bad, ^fatal(%r0 : i64), ^flush0
  ^flush0:
    %f0 = func.call @flush(%c) : (!llvm.ptr) -> i64
    %f0bad = arith.cmpi ne, %f0, %c0 : i64
    cf.cond_br %f0bad, ^fatal(%f0 : i64), ^loop
  ^loop:
    %done = func.call @tls_hs_done(%hs) : (!llvm.ptr) -> i64
    %fin = arith.cmpi ne, %done, %c0 : i64
    cf.cond_br %fin, ^ret(%c0 : i64), ^read
  ^read:
    %one = arith.constant 1 : i64
    %tp = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %n = func.call @next_record(%c, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %nbad = arith.cmpi slt, %n, %c0 : i64
    %eag = arith.constant -11 : i64
    %nagain = arith.cmpi eq, %n, %eag : i64
    cf.cond_br %nagain, ^ret(%n : i64), ^nchk
  ^nchk:
    cf.cond_br %nbad, ^fatal(%n : i64), ^type
  ^type:
    %t = llvm.load %tp : !llvm.ptr -> i64
    %isapp = arith.cmpi eq, %t, %c23 : i64
    cf.cond_br %isapp, ^fatal(%eunexp : i64), ^ctl
  ^ctl:
    %r = func.call @control(%c, %t, %n) : (!llvm.ptr, i64, i64) -> i64
    %closed = arith.cmpi eq, %r, %c1 : i64
    cf.cond_br %closed, ^fatal(%econn : i64), ^check
  ^check:
    %rbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rbad, ^fatal(%r : i64), ^loop
  ^fatal(%e: i64):
    %f = func.call @fatal(%c, %e) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%f : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @tls_write(%c: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c23 = arith.constant 23 : i64
    %epipe = arith.constant -32 : i64
    %einval = arith.constant -22 : i64
    %old = layout.load %c, @tls_conn::@error : !llvm.ptr -> i64
    %had = arith.cmpi ne, %old, %c0 : i64
    cf.cond_br %had, ^ret(%old : i64), ^state
  ^state:
    %hs = func.call @tls_conn_hs(%c) : (!llvm.ptr) -> !llvm.ptr
    %done = func.call @tls_hs_done(%hs) : (!llvm.ptr) -> i64
    %notyet = arith.cmpi eq, %done, %c0 : i64
    cf.cond_br %notyet, ^ret(%einval : i64), ^open
  ^open:
    %wc = layout.load %c, @tls_conn::@we_closed : !llvm.ptr -> i64
    %wclosed = arith.cmpi ne, %wc, %c0 : i64
    cf.cond_br %wclosed, ^ret(%epipe : i64), ^send
  ^send:
    // Rekey before the write key has protected 2^24 records (RFC 8446
    // section 5.5; AES-GCM is safe to about 2^24.5 full records).
    %wrk = layout.addr %c, @tls_conn::@wr : !llvm.ptr
    %wseq = layout.load %wrk, @tls_aead::@seq : !llvm.ptr -> i64
    %limit = arith.constant 16777216 : i64
    %old_key = arith.cmpi uge, %wseq, %limit : i64
    cf.cond_br %old_key, ^rekey, ^seal
  ^rekey:
    %ku = func.call @tls_key_update(%c, %c0) : (!llvm.ptr, i64) -> i64
    %kubad = arith.cmpi ne, %ku, %c0 : i64
    %kunr = arith.cmpi eq, %ku, %einval : i64
    %kufail = arith.xori %kunr, %kubad : i1
    cf.cond_br %kufail, ^ret(%ku : i64), ^seal
  ^seal:
    %r = func.call @put_data(%c, %c23, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rbad, ^fatal(%r : i64), ^flush
  ^flush:
    %f = func.call @flush(%c) : (!llvm.ptr) -> i64
    %fbad = arith.cmpi ne, %f, %c0 : i64
    cf.cond_br %fbad, ^fatal(%f : i64), ^ret(%len : i64)
  ^fatal(%e: i64):
    %fe = func.call @fatal(%c, %e) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%fe : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Application data ready to read: the unread rest of the current
  // record (> 0, at the plaintext pointer), 0 once the peer sent
  // close_notify, or an error; reads records (handling post-handshake
  // messages) until one of these.
  func.func private @ready(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c23 = arith.constant 23 : i64
    %einval = arith.constant -22 : i64
    %old = layout.load %c, @tls_conn::@error : !llvm.ptr -> i64
    %had = arith.cmpi ne, %old, %c0 : i64
    cf.cond_br %had, ^ret(%old : i64), ^state
  ^state:
    %hs = func.call @tls_conn_hs(%c) : (!llvm.ptr) -> !llvm.ptr
    %done = func.call @tls_hs_done(%hs) : (!llvm.ptr) -> i64
    %notyet = arith.cmpi eq, %done, %c0 : i64
    cf.cond_br %notyet, ^ret(%einval : i64), ^buffered
  ^buffered:
    %left = layout.load %c, @tls_conn::@pt_left : !llvm.ptr -> i64
    %have = arith.cmpi ne, %left, %c0 : i64
    cf.cond_br %have, ^ret(%left : i64), ^eofcheck
  ^eofcheck:
    %pc = layout.load %c, @tls_conn::@peer_closed : !llvm.ptr -> i64
    %peerclosed = arith.cmpi ne, %pc, %c0 : i64
    cf.cond_br %peerclosed, ^ret(%c0 : i64), ^read
  ^read:
    %one = arith.constant 1 : i64
    %tp = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %n = func.call @next_record(%c, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %nbad = arith.cmpi slt, %n, %c0 : i64
    %eag = arith.constant -11 : i64
    %nagain = arith.cmpi eq, %n, %eag : i64
    cf.cond_br %nagain, ^ret(%n : i64), ^nchk
  ^nchk:
    cf.cond_br %nbad, ^fatal(%n : i64), ^type
  ^type:
    %t = llvm.load %tp : !llvm.ptr -> i64
    %isapp = arith.cmpi eq, %t, %c23 : i64
    cf.cond_br %isapp, ^app, ^ctl
  ^app:
    layout.store %n, %c, @tls_conn::@pt_left : i64, !llvm.ptr
    cf.br ^buffered
  ^ctl:
    %r = func.call @control(%c, %t, %n) : (!llvm.ptr, i64, i64) -> i64
    %closed = arith.cmpi eq, %r, %c1 : i64
    cf.cond_br %closed, ^ret(%c0 : i64), ^check
  ^check:
    %rbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rbad, ^fatal(%r : i64), ^buffered
  ^fatal(%e: i64):
    %fe = func.call @fatal(%c, %e) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%fe : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @tls_read_consume(%c: !llvm.ptr, %n: i64) {
    %off = layout.load %c, @tls_conn::@pt_off : !llvm.ptr -> i64
    %left = layout.load %c, @tls_conn::@pt_left : !llvm.ptr -> i64
    %k = arith.minui %n, %left : i64
    %noff = arith.addi %off, %k : i64
    %nleft = arith.subi %left, %k : i64
    layout.store %noff, %c, @tls_conn::@pt_off : i64, !llvm.ptr
    layout.store %nleft, %c, @tls_conn::@pt_left : i64, !llvm.ptr
    return
  }

  func.func @tls_read_view(%c: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = func.call @ready(%c) : (!llvm.ptr) -> i64
    %got = arith.cmpi sgt, %n, %c0 : i64
    scf.if %got {
      %p = func.call @plaintext(%c) : (!llvm.ptr) -> !llvm.ptr
      llvm.store %p, %out : !llvm.ptr, !llvm.ptr
    }
    return %n : i64
  }

  func.func @tls_read(%c: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = func.call @ready(%c) : (!llvm.ptr) -> i64
    %got = arith.cmpi sgt, %n, %c0 : i64
    %r = scf.if %got -> (i64) {
      %p = func.call @plaintext(%c) : (!llvm.ptr) -> !llvm.ptr
      %k = arith.minui %n, %cap : i64
      %m = llvm.call @memcpy(%buf, %p, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @tls_read_consume(%c, %k) : (!llvm.ptr, i64) -> ()
      scf.yield %k : i64
    } else {
      scf.yield %n : i64
    }
    return %r : i64
  }

  func.func @tls_key_update(%c: !llvm.ptr, %request: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %old = layout.load %c, @tls_conn::@error : !llvm.ptr -> i64
    %had = arith.cmpi ne, %old, %c0 : i64
    cf.cond_br %had, ^ret(%old : i64), ^go
  ^go:
    %hs = func.call @tls_conn_hs(%c) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @tls_hs_key_update(%hs, %request) : (!llvm.ptr, i64) -> i64
    %einval = arith.constant -22 : i64
    %notready = arith.cmpi eq, %r, %einval : i64
    cf.cond_br %notready, ^ret(%r : i64), ^sent
  ^sent:
    %rbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rbad, ^fatal(%r : i64), ^flush
  ^flush:
    %f = func.call @flush(%c) : (!llvm.ptr) -> i64
    %fbad = arith.cmpi ne, %f, %c0 : i64
    cf.cond_br %fbad, ^fatal(%f : i64), ^ret(%c0 : i64)
  ^fatal(%e: i64):
    %fe = func.call @fatal(%c, %e) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%fe : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @tls_close(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c21 = arith.constant 21 : i64
    %old = layout.load %c, @tls_conn::@error : !llvm.ptr -> i64
    %had = arith.cmpi ne, %old, %c0 : i64
    cf.cond_br %had, ^ret(%old : i64), ^check
  ^check:
    %wc = layout.load %c, @tls_conn::@we_closed : !llvm.ptr -> i64
    %already = arith.cmpi ne, %wc, %c0 : i64
    cf.cond_br %already, ^ret(%c0 : i64), ^send
  ^send:
    layout.store %c1, %c, @tls_conn::@we_closed : i64, !llvm.ptr
    // close_notify: level warning (1), description 0.
    %a = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    %w1 = arith.constant 1 : i8
    %z = arith.constant 0 : i8
    llvm.store %w1, %a : i8, !llvm.ptr
    %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %z, %a1 : i8, !llvm.ptr
    %r = func.call @put_record(%c, %c21, %a, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rbad, ^ret(%r : i64), ^flush
  ^flush:
    %f = func.call @flush(%c) : (!llvm.ptr) -> i64
    cf.br ^ret(%f : i64)
  ^ret(%v: i64):
    return %v : i64
  }
}
