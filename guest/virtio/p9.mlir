// virtio-9p driver and 9P2000.L client (virtio 1.2 §5.x "9P transport",
// spec §15.5: an optional host-export adapter, not the native store).
// Negotiated when offered: VIRTIO_9P_MOUNT_TAG (0, the configuration space
// holds @virtio_9p_config {u16 tag_len, tag[tag_len]}).
//
// One request queue; a 9P exchange is one chain {T-message out, R-message
// buffer(s) in}, issued with vq_call (synchronous; independent
// callers run concurrently, each with its own buffers and tag).  Messages
// are size[4] type[1] tag[2] body, little-endian and unaligned (records
// in layout/p9.mlir, all fields byte arrays: stored with alignment-1
// stores, read with le*_ld), strings u16 length + bytes.  Every message
// but Tread uses T and R buffers of P9_CTL_MSG (8 KiB) bytes each, one
// allocation per request (-ENOMEM when it fails); a Tread's chain is {T}
// / {11-byte R header, caller's buffer}, both headers on the caller's
// stack, so Rread data lands in place with no allocation, msize-sized
// buffer or copy.
// At probe the client sends Tversion (msize P9_MSIZE = 512 KiB, Linux's
// virtio 9p default; QEMU warns that msize <= 8192 degrades performance)
// and adopts the server's Rversion msize (256..512 KiB), then
// Tattach (fid 0, afid NOFID, uname "", aname "", n_uname 0) so fid 0 is
// the export's root.  An Rlerror answer becomes -ecode.
//
//   p9_probe(pci) -> 0|err        bind the first 9P device (device_init);
//                                 -EBUSY for a second one
//   p9_remove(pci) -> 0|-ENODEV   release the bound device pci
//                                 (device_remove, io/device.mlir): closed,
//                                 unpublished (later operations answer
//                                 -ENODEV, p9_present false), the
//                                 exchanges inside drained (-EIO on the
//                                 closed device), unbound so a later
//                                 device binds and attaches afresh; fids
//                                 are never reused across devices (the
//                                 counter keeps running), so a fid of the
//                                 removed session names nothing on the new
//                                 one; -ENODEV when pci is not the bound
//                                 device
//   p9_present() -> i1, p9_tag() -> mount tag (NUL-terminated), p9_msize()
//   p9_walk(path) -> fid|err      Twalk from the root over the '/'-separated
//                                 components of path (at most 16, each at
//                                 most 255 bytes); -ENOENT when a component
//                                 does not exist
//   p9_open(fid, flags) -> iounit|err     Tlopen (flags: Linux O_*)
//   p9_size(fid) -> bytes|err     Tgetattr (P9_GETATTR_SIZE)
//   p9_read(fid, off, buf, len) -> bytes read|err   Tread, split to msize,
//                                 the chunks outstanding at once
//
// Read grain (test_p9_read_big, a 16 MiB host file, 4 vCPUs pinned
// SCHED_RR, best of 3 per boot, MB/s ranges over 4 boots): Tread size
// 8181 (the old msize 8192) serial 194-237 / parallel 1396-1563, 32 KiB
// 614-850 / 4579-6822, 128 KiB 1756-2301 / 13087-20167, 512 KiB - 11
// 3314-3675 / 21088-28155: throughput grows with the message size at
// every step (per-request cost dominates), so the split uses the whole
// negotiated msize, and p9_read of the file runs at 15633-24598 MB/s,
// 10-16x the 8 KiB-message path.
//   p9_clunk(fid) -> 0|err        Tclunk
// Operator interface: the shell's `p9` command (apps/cmd_dev.mlir).
module {
  llvm.mlir.global internal @p9_q() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @p9_msz(0 : i64) {alignment = 8 : i64} : i64
  // The bound device and the exchanges inside @call (io/drvusers.mlir).
  llvm.mlir.global internal @p9_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @p9_users(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @p9_gone("p9: removed\0A\00")
  llvm.mlir.global internal @p9_nextfid(1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @p9_nexttag(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @p9_tagbuf(dense<0> : tensor<33xi8>) {alignment = 8 : i64} : !llvm.array<33 x i8>
  llvm.mlir.global internal constant @p9_ver("9P2000.L")
  llvm.mlir.global internal constant @p9_ready("p9: mounted \00")
  llvm.mlir.global internal constant @p9_bad("p9: setup failed \00")
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read8(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read16(!llvm.ptr, i64) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_call(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @le16_ld(!llvm.ptr) -> i64
  func.func private @le32_ld(!llvm.ptr) -> i64
  func.func private @le64_ld(!llvm.ptr) -> i64

  //===-- wire helpers --------------------------------------------------===//

  // Little-endian 16 / 32 / 64-bit store of v at p (any alignment).
  func.func private @wr16(%p: !llvm.ptr, %v: i64) {
    %t = arith.trunci %v : i64 to i16
    llvm.store %t, %p {alignment = 1 : i64} : i16, !llvm.ptr
    return
  }
  func.func private @wr32(%p: !llvm.ptr, %v: i64) {
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %p {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }
  func.func private @wr64(%p: !llvm.ptr, %v: i64) {
    llvm.store %v, %p {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }
  // String s[0..len) at byte i of message p; returns the offset after it.
  func.func private @put_str(%p: !llvm.ptr, %i: i64, %s: !llvm.ptr, %len: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %lp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @wr16(%lp, %len) : (!llvm.ptr, i64) -> ()
    %d = arith.addi %i, %c2 : i64
    %dp = llvm.getelementptr %p[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%dp, %s, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %e = arith.addi %d, %len : i64
    return %e : i64
  }
  // Header for a T-message of type `t`; the size is filled by @call.
  func.func private @hdr(%p: !llvm.ptr, %t: i64) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @p9_nexttag : !llvm.ptr
    %o = llvm.atomicrmw add %g, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %mask = arith.constant 65534 : i64
    %tag = arith.remui %o, %mask : i64
    %tp = layout.addr %p, @p9_hdr::@type : !llvm.ptr
    %t8 = arith.trunci %t : i64 to i8
    llvm.store %t8, %tp : i8, !llvm.ptr
    %gp = layout.addr %p, @p9_hdr::@tag : !llvm.ptr
    func.call @wr16(%gp, %tag) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @msg_type(%p: !llvm.ptr) -> i64 {
    %tp = layout.addr %p, @p9_hdr::@type : !llvm.ptr
    %t8 = llvm.load %tp : !llvm.ptr -> i8
    %t = arith.extui %t8 : i8 to i64
    return %t : i64
  }
  func.func private @msg_tag(%p: !llvm.ptr) -> i64 {
    %gp = layout.addr %p, @p9_hdr::@tag : !llvm.ptr
    %v = func.call @le16_ld(%gp) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func private @msize() -> i64 {
    %g = llvm.mlir.addressof @p9_msz : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  // Sends T (len bytes, header from @hdr) and receives R into r (cap
  // bytes), then, when xin > 0, the rest of R straight into xi[0..xin)
  // (one chain {T} / {r, xi}: Rread data lands in the caller's buffer).
  // Checks the R header: R type must be T type + 1 and tags must match;
  // Rlerror (type 7) gives -ecode; else -EIO.  The used length on success.
  func.func private @xchg(%t: !llvm.ptr, %len: i64, %r: !llvm.ptr, %cap: i64, %xi: !llvm.ptr, %xin: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = layout.size @p9_hdr
    %c11 = layout.size @p9_rlerror
    %rlerror = arith.constant 7 : i64
    %eio = arith.constant -5 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gu = llvm.mlir.addressof @p9_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @p9_q : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %res = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %sp = layout.addr %t, @p9_hdr::@size : !llvm.ptr
      func.call @wr32(%sp, %len) : (!llvm.ptr, i64) -> ()
      %tmo = arith.constant 5000000000 : i64
      %s0 = io.sg_new : !io.sg<3>
      %s1 = io.sg_push %s0, %t, %len : !io.sg<3>
      %s2 = io.sg_push %s1, %r, %cap : !io.sg<3>
      %hx = arith.cmpi ne, %xin, %c0 : i64
      %s3 = scf.if %hx -> (!io.sg<3>) {
        %x = io.sg_push %s2, %xi, %xin : !io.sg<3>
        scf.yield %x : !io.sg<3>
      } else {
        scf.yield %s2 : !io.sg<3>
      }
      %nall = io.sg_len %s3 : !io.sg<3>
      %nin = arith.subi %nall, %c1 : i64
      %sg = io.sg_data %s3 : !io.sg<3>
      %got0 = llvm.call @vq_call(%q, %sg, %c1, %nin, %tmo) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %ok0 = arith.cmpi sge, %got0, %c0 : i64
      %few = arith.cmpi slt, %got0, %c7 : i64
      %short = arith.andi %ok0, %few : i1
      %got = arith.select %short, %eio, %got0 : i64
      %failed = arith.cmpi slt, %got, %c0 : i64
      %rr = scf.if %failed -> (i64) {
        scf.yield %got : i64
      } else {
        %ttype = func.call @msg_type(%t) : (!llvm.ptr) -> i64
        %rtype = func.call @msg_type(%r) : (!llvm.ptr) -> i64
        %ttag = func.call @msg_tag(%t) : (!llvm.ptr) -> i64
        %rtag = func.call @msg_tag(%r) : (!llvm.ptr) -> i64
        %want = arith.addi %ttype, %c1 : i64
        %okt = arith.cmpi eq, %rtype, %want : i64
        %oktag = arith.cmpi eq, %rtag, %ttag : i64
        %ok = arith.andi %okt, %oktag : i1
        %lerr = arith.cmpi eq, %rtype, %rlerror : i64
        %haslen = arith.cmpi uge, %got, %c11 : i64
        %lerr2 = arith.andi %lerr, %haslen : i1
        %ep = layout.addr %r, @p9_rlerror::@ecode : !llvm.ptr
        %code = func.call @le32_ld(%ep) : (!llvm.ptr) -> i64
        %neg = arith.subi %c0, %code : i64
        %e1 = arith.select %lerr2, %neg, %eio : i64
        %e2 = arith.select %ok, %got, %e1 : i64
        scf.yield %e2 : i64
      }
      scf.yield %rr : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %res : i64
  }
  // @xchg without the caller buffer: 0 or -errno.
  func.func private @call(%t: !llvm.ptr, %len: i64, %r: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %u = func.call @xchg(%t, %len, %r, %cap, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %u, %c0 : i64
    %v = arith.select %bad, %u, %c0 : i64
    return %v : i64
  }

  // T and R buffers of P9_CTL_MSG bytes each for every message but
  // Tread's (whose data bypasses them), one allocation: T, then R.  Both
  // null when memory runs out (the caller answers -ENOMEM).
  func.func private @bufs() -> (!llvm.ptr, !llvm.ptr) {
    %n = layout.constant @P9_CTL_MSG
    %two = arith.constant 2 : i64
    %all = arith.muli %n, %two : i64
    %t = llvm.call @alloc(%all) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %t, %null : !llvm.ptr
    %r0 = llvm.getelementptr %t[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = llvm.select %none, %null, %r0 : i1, !llvm.ptr
    return %t, %r : !llvm.ptr, !llvm.ptr
  }
  func.func private @release(%t: !llvm.ptr) {
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return
  }

  //===-- operations ----------------------------------------------------===//

  // Tversion / Rversion: @p9_version, then the version string bytes.
  func.func private @version(%want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c11 = layout.offset @p9_version::@version_len
    %c100 = arith.constant 100 : i64
    %c256 = arith.constant 256 : i64
    %notag = arith.constant 65535 : i64
    %ctl = layout.constant @P9_CTL_MSG
    %t, %r = func.call @bufs() : () -> (!llvm.ptr, !llvm.ptr)
    %nobuf_z = llvm.mlir.zero : !llvm.ptr
    %nobuf = llvm.icmp "eq" %t, %nobuf_z : !llvm.ptr
    cf.cond_br %nobuf, ^nomem, ^go
  ^go:
    func.call @hdr(%t, %c100) : (!llvm.ptr, i64) -> ()
    %gp = layout.addr %t, @p9_hdr::@tag : !llvm.ptr
    func.call @wr16(%gp, %notag) : (!llvm.ptr, i64) -> ()
    %mp = layout.addr %t, @p9_version::@msize : !llvm.ptr
    func.call @wr32(%mp, %want) : (!llvm.ptr, i64) -> ()
    %v = llvm.mlir.addressof @p9_ver : !llvm.ptr
    %end = func.call @put_str(%t, %c11, %v, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rc = func.call @call(%t, %end, %r, %ctl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    %res = scf.if %ok -> (i64) {
      %rmp = layout.addr %r, @p9_version::@msize : !llvm.ptr
      %ms = func.call @le32_ld(%rmp) : (!llvm.ptr) -> i64
      %rvl = layout.addr %r, @p9_version::@version_len : !llvm.ptr
      %vl = func.call @le16_ld(%rvl) : (!llvm.ptr) -> i64
      %c13 = layout.size @p9_version
      %vp = llvm.getelementptr %r[%c13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b0 = llvm.load %vp : !llvm.ptr -> i8
      // The server must answer "9P2000.L" (it answers "unknown" otherwise).
      %vok0 = arith.cmpi eq, %vl, %c8 : i64
      %nine = arith.constant 57 : i8
      %vok1 = arith.cmpi eq, %b0, %nine : i8
      %vok = arith.andi %vok0, %vok1 : i1
      %small = arith.cmpi ult, %ms, %c256 : i64
      %big = arith.cmpi ugt, %ms, %want : i64
      %range = arith.ori %small, %big : i1
      %eproto = arith.constant -71 : i64
      %good = arith.xori %range, %vok : i1
      %good1 = arith.andi %good, %vok : i1
      %x = arith.select %good1, %ms, %eproto : i64
      scf.yield %x : i64
    } else {
      scf.yield %rc : i64
    }
    func.call @release(%t) : (!llvm.ptr) -> ()
    return %res : i64
  ^nomem:
    %enomem_r = arith.constant -12 : i64
    return %enomem_r : i64
  }

  // Tattach: @p9_tattach, uname[s] aname[s] n_uname[4].
  func.func private @attach() -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c15 = layout.size @p9_tattach
    %c104 = arith.constant 104 : i64
    %nofid = arith.constant 4294967295 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ctl = layout.constant @P9_CTL_MSG
    %t, %r = func.call @bufs() : () -> (!llvm.ptr, !llvm.ptr)
    %nobuf_z = llvm.mlir.zero : !llvm.ptr
    %nobuf = llvm.icmp "eq" %t, %nobuf_z : !llvm.ptr
    cf.cond_br %nobuf, ^nomem, ^go
  ^go:
    func.call @hdr(%t, %c104) : (!llvm.ptr, i64) -> ()
    %fp = layout.addr %t, @p9_tattach::@fid : !llvm.ptr
    func.call @wr32(%fp, %c0) : (!llvm.ptr, i64) -> ()
    %ap = layout.addr %t, @p9_tattach::@afid : !llvm.ptr
    func.call @wr32(%ap, %nofid) : (!llvm.ptr, i64) -> ()
    %e1 = func.call @put_str(%t, %c15, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e2 = func.call @put_str(%t, %e1, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %np = llvm.getelementptr %t[%e2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @wr32(%np, %c0) : (!llvm.ptr, i64) -> ()
    %end = arith.addi %e2, %c4 : i64
    %rc = func.call @call(%t, %end, %r, %ctl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    func.call @release(%t) : (!llvm.ptr) -> ()
    return %rc : i64
  ^nomem:
    %enomem_r = arith.constant -12 : i64
    return %enomem_r : i64
  }

  func.func @p9_walk(%path: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c17 = layout.size @p9_twalk
    %c110 = arith.constant 110 : i64
    %c255 = arith.constant 255 : i64
    %z8 = arith.constant 0 : i8
    %slash = arith.constant 47 : i8
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %ctl = layout.constant @P9_CTL_MSG
    %t, %r = func.call @bufs() : () -> (!llvm.ptr, !llvm.ptr)
    %nobuf_z = llvm.mlir.zero : !llvm.ptr
    %nobuf = llvm.icmp "eq" %t, %nobuf_z : !llvm.ptr
    cf.cond_br %nobuf, ^nomem, ^go
  ^go:
    %g = llvm.mlir.addressof @p9_nextfid : !llvm.ptr
    %fid = llvm.atomicrmw add %g, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    func.call @hdr(%t, %c110) : (!llvm.ptr, i64) -> ()
    %wfp = layout.addr %t, @p9_twalk::@fid : !llvm.ptr
    func.call @wr32(%wfp, %c0) : (!llvm.ptr, i64) -> ()
    %wnp = layout.addr %t, @p9_twalk::@newfid : !llvm.ptr
    func.call @wr32(%wnp, %fid) : (!llvm.ptr, i64) -> ()
    // Components: every non-empty run between '/' (or the end) is one.
    // State st: 0 scanning, 1 done, -1 bad path.
    %ms = func.call @msize() : () -> i64
    %cap = arith.minui %ctl, %ms : i64
    %limit = arith.subi %cap, %c4 : i64
    %scan:5 = scf.while (%i = %c0, %start = %c0, %pos = %c17, %n = %c0, %st = %c0) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %go = arith.cmpi eq, %st, %c0 : i64
      scf.condition(%go) %i, %start, %pos, %n, %st : i64, i64, i64, i64, i64
    } do {
    ^bb0(%i0: i64, %s0: i64, %p0: i64, %n0: i64, %st0: i64):
      %p = llvm.getelementptr %path[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %p : !llvm.ptr -> i8
      %end = arith.cmpi eq, %ch, %z8 : i8
      %sep = arith.cmpi eq, %ch, %slash : i8
      %cut = arith.ori %end, %sep : i1
      %len = arith.subi %i0, %s0 : i64
      %nonempty = arith.cmpi ne, %len, %c0 : i64
      %emit = arith.andi %cut, %nonempty : i1
      %long = arith.cmpi ugt, %len, %c255 : i64
      %many = arith.cmpi uge, %n0, %c16 : i64
      %room0 = arith.addi %p0, %len : i64
      %room1 = arith.addi %room0, %c2 : i64
      %full = arith.cmpi ugt, %room1, %limit : i64
      %b0 = arith.ori %long, %many : i1
      %bad0 = arith.ori %b0, %full : i1
      %bad = arith.andi %emit, %bad0 : i1
      %true = arith.constant true
      %good = arith.xori %bad, %true : i1
      %write = arith.andi %emit, %good : i1
      %np = scf.if %write -> (i64) {
        %sp = llvm.getelementptr %path[%s0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = func.call @put_str(%t, %p0, %sp, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %p0 : i64
      }
      %n1 = arith.addi %n0, %c1 : i64
      %nn = arith.select %emit, %n1, %n0 : i64
      %next = arith.addi %i0, %c1 : i64
      %s1 = arith.select %cut, %next, %s0 : i64
      %m1 = arith.constant -1 : i64
      %st1 = arith.select %end, %c1, %c0 : i64
      %st2 = arith.select %bad, %m1, %st1 : i64
      scf.yield %next, %s1, %np, %nn, %st2 : i64, i64, i64, i64, i64
    }
    %count = arith.addi %scan#3, %c0 : i64
    %badpath = arith.cmpi slt, %scan#4, %c0 : i64
    %res = scf.if %badpath -> (i64) {
      scf.yield %einval : i64
    } else {
      %nwp = layout.addr %t, @p9_twalk::@nwname : !llvm.ptr
      func.call @wr16(%nwp, %count) : (!llvm.ptr, i64) -> ()
      %rc = func.call @call(%t, %scan#2, %r, %ctl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %rc, %c0 : i64
      %v = scf.if %ok -> (i64) {
        // Rwalk nwqid[2]: fewer qids than names means a component is missing.
        %nqp = layout.addr %r, @p9_rwalk::@nwqid : !llvm.ptr
        %nq = func.call @le16_ld(%nqp) : (!llvm.ptr) -> i64
        %all = arith.cmpi eq, %nq, %count : i64
        %fv = arith.select %all, %fid, %enoent : i64
        scf.yield %fv : i64
      } else {
        scf.yield %rc : i64
      }
      scf.yield %v : i64
    }
    func.call @release(%t) : (!llvm.ptr) -> ()
    return %res : i64
  ^nomem:
    %enomem_r = arith.constant -12 : i64
    return %enomem_r : i64
  }

  // T and R buffers with T's header and fid (@p9_fid_msg) written (null
  // when memory runs out); the caller adds its fields and sends with
  // @call.
  func.func private @fid_msg(%type: i64, %fid: i64) -> (!llvm.ptr, !llvm.ptr) {
    %t, %r = func.call @bufs() : () -> (!llvm.ptr, !llvm.ptr)
    %null = llvm.mlir.zero : !llvm.ptr
    %have = llvm.icmp "ne" %t, %null : !llvm.ptr
    scf.if %have {
      func.call @hdr(%t, %type) : (!llvm.ptr, i64) -> ()
      %fp = layout.addr %t, @p9_fid_msg::@fid : !llvm.ptr
      func.call @wr32(%fp, %fid) : (!llvm.ptr, i64) -> ()
    }
    return %t, %r : !llvm.ptr, !llvm.ptr
  }

  // Tlopen (@p9_tlopen) -> Rlopen (@p9_rlopen).
  func.func @p9_open(%fid: i64, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %t, %r = func.call @fid_msg(%c12, %fid) : (i64, i64) -> (!llvm.ptr, !llvm.ptr)
    %nobuf_z = llvm.mlir.zero : !llvm.ptr
    %nobuf = llvm.icmp "eq" %t, %nobuf_z : !llvm.ptr
    cf.cond_br %nobuf, ^nomem, ^go
  ^go:
    %flp = layout.addr %t, @p9_tlopen::@flags : !llvm.ptr
    func.call @wr32(%flp, %flags) : (!llvm.ptr, i64) -> ()
    %len = layout.size @p9_tlopen
    %ctl = layout.constant @P9_CTL_MSG
    %rc = func.call @call(%t, %len, %r, %ctl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    %iop = layout.addr %r, @p9_rlopen::@iounit : !llvm.ptr
    %io = func.call @le32_ld(%iop) : (!llvm.ptr) -> i64
    %v = arith.select %ok, %io, %rc : i64
    func.call @release(%t) : (!llvm.ptr) -> ()
    return %v : i64
  ^nomem:
    %enomem_r = arith.constant -12 : i64
    return %enomem_r : i64
  }

  // Tgetattr (@p9_tgetattr, request_mask P9_GETATTR_SIZE 0x200) ->
  // Rgetattr (@p9_rgetattr).
  func.func @p9_size(%fid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c24 = arith.constant 24 : i64
    %mask = arith.constant 512 : i64
    %eio = arith.constant -5 : i64
    %t, %r = func.call @fid_msg(%c24, %fid) : (i64, i64) -> (!llvm.ptr, !llvm.ptr)
    %nobuf_z = llvm.mlir.zero : !llvm.ptr
    %nobuf = llvm.icmp "eq" %t, %nobuf_z : !llvm.ptr
    cf.cond_br %nobuf, ^nomem, ^go
  ^go:
    %mp = layout.addr %t, @p9_tgetattr::@request_mask : !llvm.ptr
    func.call @wr64(%mp, %mask) : (!llvm.ptr, i64) -> ()
    %len = layout.size @p9_tgetattr
    %ctl = layout.constant @P9_CTL_MSG
    %rc = func.call @call(%t, %len, %r, %ctl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    %vp = layout.addr %r, @p9_rgetattr::@valid : !llvm.ptr
    %valid = func.call @le64_ld(%vp) : (!llvm.ptr) -> i64
    %hs0 = arith.andi %valid, %mask : i64
    %hs = arith.cmpi ne, %hs0, %c0 : i64
    %szp = layout.addr %r, @p9_rgetattr::@size : !llvm.ptr
    %sz = func.call @le64_ld(%szp) : (!llvm.ptr) -> i64
    %v0 = arith.select %hs, %sz, %eio : i64
    %v = arith.select %ok, %v0, %rc : i64
    func.call @release(%t) : (!llvm.ptr) -> ()
    return %v : i64
  ^nomem:
    %enomem_r = arith.constant -12 : i64
    return %enomem_r : i64
  }

  // Tread (@p9_tread) -> Rread (@p9_rread) then data.
  // One Tread of n bytes at pos into dst: bytes read or -errno (-EIO
  // when the reply claims more than asked or more than arrived).  The
  // request's two header buffers (23 and 11 bytes) live on this stack
  // (vq_call is synchronous; a timeout recovers the queue before it
  // returns; io/vring.mlir translates stack pages); the data goes
  // straight into dst as the chain's second device-writable element
  // (zero copy, as Linux's p9_client_zc_rpc), so no msize-sized buffer
  // exists per request.
  func.func private @read_chunk(%fid: i64, %pos: i64, %dst: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c11 = layout.size @p9_rread
    %c116 = arith.constant 116 : i64
    %eio = arith.constant -5 : i64
    %tlen = layout.size @p9_tread
    %t = llvm.alloca %tlen x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r = llvm.alloca %c11 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @hdr(%t, %c116) : (!llvm.ptr, i64) -> ()
    %fp = layout.addr %t, @p9_tread::@fid : !llvm.ptr
    func.call @wr32(%fp, %fid) : (!llvm.ptr, i64) -> ()
    %op = layout.addr %t, @p9_tread::@offset : !llvm.ptr
    func.call @wr64(%op, %pos) : (!llvm.ptr, i64) -> ()
    %cp = layout.addr %t, @p9_tread::@count : !llvm.ptr
    func.call @wr32(%cp, %n) : (!llvm.ptr, i64) -> ()
    %used = func.call @xchg(%t, %tlen, %r, %c11, %dst, %n) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %used, %c0 : i64
    %out = scf.if %ok -> (i64) {
      %gp = layout.addr %r, @p9_rread::@count : !llvm.ptr
      %got = func.call @le32_ld(%gp) : (!llvm.ptr) -> i64
      %over = arith.cmpi ugt, %got, %n : i64
      %data = arith.subi %used, %c11 : i64
      %lost = arith.cmpi slt, %data, %got : i64
      %bad = arith.ori %over, %lost : i1
      %o2 = arith.select %bad, %eio, %got : i64
      scf.yield %o2 : i64
    } else {
      scf.yield %used : i64
    }
    return %out : i64
  }

  // Tread split at msize - 11 bytes (the largest Rread payload) per
  // message, the grain test_p9_read_big measured best (see the header).
  // A read of one chunk is one request; a longer one sends every chunk at
  // once (one blocking
  // work.parallel_for iteration each, eager workers, up to
  // PFOR_BLOCKING_WORKERS outstanding, each with its own tag and buffers:
  // several outstanding Treads, as Linux's netfs read-ahead for 9P issues)
  // and returns the bytes up to the first short chunk (end of file) or
  // the error of the first failed chunk before it.
  func.func @p9_read(%fid: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c11 = layout.size @p9_rread
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ms = func.call @msize() : () -> i64
    %chunk = arith.subi %ms, %c11 : i64
    %one = arith.cmpi ule, %len, %chunk : i64
    %v = scf.if %one -> (i64) {
      %x = func.call @read_chunk(%fid, %off, %buf, %len) : (i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %cm1 = arith.subi %chunk, %c1 : i64
      %l1 = arith.addi %len, %cm1 : i64
      %k = arith.divui %l1, %chunk : i64
      %bytes = arith.muli %k, %c8 : i64
      %res = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %nomem = llvm.icmp "eq" %res, %null : !llvm.ptr
      %x = scf.if %nomem -> (i64) {
        scf.yield %enomem : i64
      } else {
        work.parallel_for %c0 to %k grain %c1 blocking {
        ^bb0(%i: i64):
          %at = arith.muli %i, %chunk : i64
          %rest = arith.subi %len, %at : i64
          %n = arith.minui %rest, %chunk : i64
          %pos = arith.addi %off, %at : i64
          %dst = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %rc = func.call @read_chunk(%fid, %pos, %dst, %n) : (i64, i64, !llvm.ptr, i64) -> i64
          %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %rc, %rp : i64, !llvm.ptr
          work.parallel_yield
        }
        %out:3 = scf.while (%i = %c0, %done = %c0, %go = %true) : (i64, i64, i1) -> (i64, i64, i1) {
          %more = arith.cmpi ult, %i, %k : i64
          %g = arith.andi %more, %go : i1
          scf.condition(%g) %i, %done, %go : i64, i64, i1
        } do {
        ^bb0(%i: i64, %done: i64, %go: i1):
          %p = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %r = llvm.load %p : !llvm.ptr -> i64
          %err = arith.cmpi slt, %r, %c0 : i64
          %at = arith.muli %i, %chunk : i64
          %rest = arith.subi %len, %at : i64
          %n = arith.minui %rest, %chunk : i64
          %full = arith.cmpi eq, %r, %n : i64
          %d1 = arith.addi %done, %r : i64
          %dn = arith.select %err, %r, %d1 : i64
          %i1 = arith.addi %i, %c1 : i64
          scf.yield %i1, %dn, %full : i64, i64, i1
        }
        llvm.call @free(%res) : (!llvm.ptr) -> ()
        scf.yield %out#1 : i64
      }
      scf.yield %x : i64
    }
    return %v : i64
  }

  // Tclunk (@p9_fid_msg).
  func.func @p9_clunk(%fid: i64) -> i64 {
    %c120 = arith.constant 120 : i64
    %t, %r = func.call @fid_msg(%c120, %fid) : (i64, i64) -> (!llvm.ptr, !llvm.ptr)
    %nobuf_z = llvm.mlir.zero : !llvm.ptr
    %nobuf = llvm.icmp "eq" %t, %nobuf_z : !llvm.ptr
    cf.cond_br %nobuf, ^nomem, ^go
  ^go:
    %len = layout.size @p9_fid_msg
    %ctl = layout.constant @P9_CTL_MSG
    %rc = func.call @call(%t, %len, %r, %ctl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    func.call @release(%t) : (!llvm.ptr) -> ()
    return %rc : i64
  ^nomem:
    %enomem_r = arith.constant -12 : i64
    return %enomem_r : i64
  }

  //===-- probe ---------------------------------------------------------===//

  // Attached (p9_dev, set once Tattach succeeded) and not removed (p9_q).
  func.func @p9_present() -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @p9_dev : !llvm.ptr
    %gq = llvm.mlir.addressof @p9_q : !llvm.ptr
    %d = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %hd = llvm.icmp "ne" %d, %null : !llvm.ptr
    %hq = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = arith.andi %hd, %hq : i1
    return %r : i1
  }
  func.func @p9_msize() -> i64 {
    %m = func.call @msize() : () -> i64
    return %m : i64
  }
  func.func @p9_tag() -> !llvm.ptr {
    %g = llvm.mlir.addressof @p9_tagbuf : !llvm.ptr
    return %g : !llvm.ptr
  }

  func.func @p9_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %want = layout.constant @P9_MSIZE
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @p9_q : !llvm.ptr
    %old = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %bound = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      // VIRTIO_9P_MOUNT_TAG (0).
      %o = llvm.call @virtio_open(%pci, %c1, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %q = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %qok = llvm.icmp "ne" %q, %null : !llvm.ptr
        %r3 = scf.if %qok -> (i64) {
          %f = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
          %ht = arith.andi %f, %c1 : i64
          %hastag = arith.cmpi ne, %ht, %c0 : i64
          scf.if %hastag {
            %otl = layout.offset @virtio_9p_config::@tag_len
            %otag = layout.offset @virtio_9p_config::@tag
            %tl = llvm.call @virtio_cfg_read16(%dev, %otl) : (!llvm.ptr, i64) -> i64
            %n = arith.minui %tl, %c32 : i64
            %tb = llvm.mlir.addressof @p9_tagbuf : !llvm.ptr
            scf.for %i = %c0 to %n step %c1 : i64 {
              %off = arith.addi %i, %otag : i64
              %b = llvm.call @virtio_cfg_read8(%dev, %off) : (!llvm.ptr, i64) -> i64
              %b8 = arith.trunci %b : i64 to i8
              %p = llvm.getelementptr %tb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              llvm.store %b8, %p : i8, !llvm.ptr
            }
          }
          %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
          %dok = arith.cmpi eq, %d, %c0 : i64
          %r4 = scf.if %dok -> (i64) {
            llvm.store %q, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %ms = func.call @version(%want) : (i64) -> i64
            %vok = arith.cmpi sgt, %ms, %c0 : i64
            %r5 = scf.if %vok -> (i64) {
              %gm = llvm.mlir.addressof @p9_msz : !llvm.ptr
              llvm.store %ms, %gm atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %a = func.call @attach() : () -> i64
              %aok = arith.cmpi eq, %a, %c0 : i64
              scf.if %aok {
                %gd = llvm.mlir.addressof @p9_dev : !llvm.ptr
                llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
                %m = llvm.mlir.addressof @p9_ready : !llvm.ptr
                llvm.call @puts(%m) : (!llvm.ptr) -> ()
                %tb = llvm.mlir.addressof @p9_tagbuf : !llvm.ptr
                llvm.call @puts(%tb) : (!llvm.ptr) -> ()
                llvm.call @putc(%nl) : (i8) -> ()
              } else {
                llvm.store %c0, %gm atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              }
              scf.yield %a : i64
            } else {
              scf.yield %ms : i64
            }
            scf.yield %r5 : i64
          } else {
            scf.yield %d : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %enomem : i64
        }
        %closefail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %closefail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
          // The queue published for the version exchange goes: the
          // driver is unbound.
          llvm.store %null, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %failed = arith.cmpi ne, %rr, %c0 : i64
      scf.if %failed {
        %m = llvm.mlir.addressof @p9_bad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %rr : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @p9_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @p9_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gq = llvm.mlir.addressof @p9_q : !llvm.ptr
      llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gu = llvm.mlir.addressof @p9_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %m = llvm.mlir.addressof @p9_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
