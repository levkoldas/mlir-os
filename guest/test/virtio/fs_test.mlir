// virtio/fs.mlir against virtiofsd in tools/verify.sh case fs and against
// tools/vhost/fs_backend.py (notification queue, 4 MiB DAX window) in case
// fs-dax (tag "r0fs"; the shared directory holds data.bin, 20000 bytes of
// (13 i + 7) & 0xff, and rw.bin, 4096 zero bytes, which this test
// overwrites with (5 i + 3) & 0xff for the host-side check; in fs-dax
// also dax.bin, 5244114 bytes of (7 i + 1) & 0xff, notes.txt (64 bytes),
// gone.txt and swap.txt).  test_fs_mq reads data.bin from every CPU
// through the request queue set.  test_fs_dax reads dax.bin through the
// 2-slot window (every chunk mapped, slots evicted and remapped, few
// requests); test_fs_notify prints "fs_test: host change <what>" lines on
// which the case's helper changes the export (append to notes.txt, unlink
// gone.txt, replace swap.txt) and waits for the notifications to reach the
// attribute and dentry caches, whose entries are valid for 3600 s.
// test_fs_parallel_rw (case fs: big.bin, 3 MiB of zeros) writes
// (11 i + 5) & 0xff over the whole file with one fs_write and reads it
// back with one fs_read, each split into max_write chunks in flight at
// once, then reads it again max_write bytes per call (one request each,
// the serial reference) and compares; prints
// "fs: 3 MiB in <k> chunks: write <us> us, read <us> us, serial read <us> us".
// The case's check verifies big.bin on the host.  The
// tests without a case list skip without touching anything when no export
// tagged "r0fs" is mounted.
module {
  llvm.mlir.global internal constant @tag_r0fs("r0fs\00")
  llvm.mlir.global internal constant @n_data("data.bin\00")
  llvm.mlir.global internal constant @n_rw("rw.bin\00")
  llvm.mlir.global internal constant @n_big("big.bin\00")
  llvm.mlir.global internal constant @m_par("fs: 3 MiB in \00")
  llvm.mlir.global internal constant @m_par_w(" chunks: write \00")
  llvm.mlir.global internal constant @m_par_r(" us, read \00")
  llvm.mlir.global internal constant @m_par_s(" us, serial read \00")
  llvm.mlir.global internal constant @m_us(" us\0A\00")
  llvm.func @fs_max_write() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.mlir.global internal constant @n_missing("missing.bin\00")
  llvm.mlir.global internal constant @n_dax("dax.bin\00")
  llvm.mlir.global internal constant @n_notes("notes.txt\00")
  llvm.mlir.global internal constant @n_gone("gone.txt\00")
  llvm.mlir.global internal constant @n_swap("swap.txt\00")
  llvm.mlir.global internal constant @hc_append("fs_test: host change append\0A\00")
  llvm.mlir.global internal constant @hc_unlink("fs_test: host change unlink\0A\00")
  llvm.mlir.global internal constant @hc_replace("fs_test: host change replace\0A\00")
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @fs_dax_slots() -> i64
  llvm.func @fs_notifications() -> i1
  llvm.mlir.global internal constant @msg_fail("fs test: failed step \00")
  llvm.mlir.global internal constant @msg_whole("fs: dax 4 MiB read us \00")
  llvm.mlir.global internal constant @msg_dax_par("fs: dax 4 MiB best of 3: one read (2 chunks in parallel) us \00")
  llvm.mlir.global internal constant @msg_dax_ser(", two 2 MiB reads us \00")
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @skip_none("fs: no export tagged r0fs\00")
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @fs_present() -> i1
  llvm.func @fs_tag() -> !llvm.ptr
  llvm.func @fs_lookup(i64, !llvm.ptr) -> i64
  llvm.func @fs_forget(i64, i64)
  llvm.func @fs_getattr(i64, !llvm.ptr) -> i64
  llvm.func @fs_open(i64, i64) -> i64
  llvm.func @fs_release(i64, i64) -> i64
  llvm.func @fs_opendir(i64) -> i64
  llvm.func @fs_releasedir(i64, i64) -> i64
  llvm.func @fs_read(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @fs_write(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @fs_readdir(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @fs_dirent(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @fs_stat(i64) -> i64
  llvm.func @fs_queues() -> !llvm.ptr
  func.func private @t_mq_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @fs_name("fs\00")
  func.func private @t_expect(i64, i1, i64) -> i64

  // buf[i] == (mul * (i + off) + add) & 0xff for i < n.
  func.func private @pattern_ok(%buf: !llvm.ptr, %n: i64, %mul: i64, %add: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %m = arith.muli %i, %mul : i64
      %v = arith.addi %m, %add : i64
      %w = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %g = llvm.load %p : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %g, %w : i8
      %e = arith.extui %ne : i1 to i64
      %b1 = arith.addi %b, %e : i64
      scf.yield %b1 : i64
    }
    %ok = arith.cmpi eq, %bad, %c0 : i64
    return %ok : i1
  }

  // Number of directory entries named `name` (len bytes) in buf.
  func.func private @count_name(%buf: !llvm.ptr, %len: i64, %name: !llvm.ptr, %nlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = layout.size @fs_dirent_out
    %z32 = arith.constant 0 : i32
    %ent = llvm.call @alloc_zeroed(%c40) : (i64) -> !llvm.ptr
    %r:2 = scf.while (%pos = %c0, %n = %c0) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi sge, %pos, %c0 : i64
      scf.condition(%go) %pos, %n : i64, i64
    } do {
    ^bb0(%p0: i64, %n0: i64):
      %next = llvm.call @fs_dirent(%buf, %len, %p0, %ent) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi sge, %next, %c0 : i64
      %hit = scf.if %ok -> (i64) {
        %l = layout.load %ent, @fs_dirent_out::@namelen : !llvm.ptr -> i64
        %p = layout.load %ent, @fs_dirent_out::@name : !llvm.ptr -> !llvm.ptr
        %same = arith.cmpi eq, %l, %nlen : i64
        %h = scf.if %same -> (i64) {
          %d = llvm.call @memcmp(%p, %name, %nlen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %eq = arith.cmpi eq, %d, %z32 : i32
          %x = arith.extui %eq : i1 to i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %h : i64
      } else {
        scf.yield %c0 : i64
      }
      %n1 = arith.addi %n0, %hit : i64
      scf.yield %next, %n1 : i64, i64
    }
    llvm.call @free(%ent) : (!llvm.ptr) -> ()
    return %r#1 : i64
  }

  // The export tagged "r0fs" is mounted.
  func.func private @mounted() -> i1 {
    %c5 = arith.constant 5 : i64
    %z32 = arith.constant 0 : i32
    %present = llvm.call @fs_present() : () -> i1
    %tag = llvm.call @fs_tag() : () -> !llvm.ptr
    %want = llvm.mlir.addressof @tag_r0fs : !llvm.ptr
    %d = llvm.call @memcmp(%tag, %want, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %istag = arith.cmpi eq, %d, %z32 : i32
    %run = arith.andi %present, %istag : i1
    return %run : i1
  }

  func.func @test_fs_fuse_ops() -> i64 attributes {test.cases = "fs,fs-dax"} {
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
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %size = arith.constant 20000 : i64
    %cap = arith.constant 32768 : i64
    %root = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %z32 = arith.constant 0 : i32
    %run = func.call @mounted() : () -> i1
    %r = scf.if %run -> (i64) {
      %asz = layout.size @fs_attr_result
      %attr = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
      %buf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
      // LOOKUP + GETATTR (the second from the attribute cache).
      %nd = llvm.mlir.addressof @n_data : !llvm.ptr
      %node = llvm.call @fs_lookup(%root, %nd) : (i64, !llvm.ptr) -> i64
      %k1 = arith.cmpi sgt, %node, %root : i64
      %f1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
      %hits0 = llvm.call @fs_stat(%c1) : (i64) -> i64
      %g1 = llvm.call @fs_getattr(%node, %attr) : (i64, !llvm.ptr) -> i64
      %sz = layout.load %attr, @fs_attr_result::@size : !llvm.ptr -> i64
      %g2 = llvm.call @fs_getattr(%node, %attr) : (i64, !llvm.ptr) -> i64
      %hits1 = llvm.call @fs_stat(%c1) : (i64) -> i64
      %k2a = arith.cmpi eq, %g1, %c0 : i64
      %k2b = arith.cmpi eq, %sz, %size : i64
      %k2c = arith.cmpi eq, %g2, %c0 : i64
      %k2d = arith.cmpi ugt, %hits1, %hits0 : i64
      %k2e = arith.andi %k2a, %k2b : i1
      %k2f = arith.andi %k2c, %k2d : i1
      %k2 = arith.andi %k2e, %k2f : i1
      %f2 = func.call @t_expect(%f1, %k2, %c2) : (i64, i1, i64) -> i64
      // OPEN read-only, READ the whole file (several requests), RELEASE.
      %fh = llvm.call @fs_open(%node, %c0) : (i64, i64) -> i64
      %n = llvm.call @fs_read(%node, %fh, %c0, %buf, %cap) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %rel = llvm.call @fs_release(%node, %fh) : (i64, i64) -> i64
      %k3a = arith.cmpi sge, %fh, %c0 : i64
      %k3b = arith.cmpi eq, %n, %size : i64
      %k3c = func.call @pattern_ok(%buf, %size, %c13, %c7) : (!llvm.ptr, i64, i64, i64) -> i1
      %k3d = arith.cmpi eq, %rel, %c0 : i64
      %k3e = arith.andi %k3a, %k3b : i1
      %k3f = arith.andi %k3c, %k3d : i1
      %k3 = arith.andi %k3e, %k3f : i1
      %f3 = func.call @t_expect(%f2, %k3, %c3) : (i64, i1, i64) -> i64
      llvm.call @fs_forget(%node, %c1) : (i64, i64) -> ()
      // READDIR of the root lists both files.
      %dh = llvm.call @fs_opendir(%root) : (i64) -> i64
      %dn = llvm.call @fs_readdir(%root, %dh, %c0, %buf, %c4096) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %nrw = llvm.mlir.addressof @n_rw : !llvm.ptr
      %h1 = func.call @count_name(%buf, %dn, %nd, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %h2 = func.call @count_name(%buf, %dn, %nrw, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %rd = llvm.call @fs_releasedir(%root, %dh) : (i64, i64) -> i64
      %k4a = arith.cmpi sge, %dh, %c0 : i64
      %k4b = arith.cmpi eq, %h1, %c1 : i64
      %k4c = arith.cmpi eq, %h2, %c1 : i64
      %k4d = arith.cmpi eq, %rd, %c0 : i64
      %k4e = arith.andi %k4a, %k4b : i1
      %k4f = arith.andi %k4c, %k4d : i1
      %k4 = arith.andi %k4e, %k4f : i1
      %f4 = func.call @t_expect(%f3, %k4, %c4) : (i64, i1, i64) -> i64
      // WRITE rw.bin (O_RDWR), read it back, size after the write.
      %wn = llvm.call @fs_lookup(%root, %nrw) : (i64, !llvm.ptr) -> i64
      %wfh = llvm.call @fs_open(%wn, %c2) : (i64, i64) -> i64
      %wbuf = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c4096 step %c1 : i64 {
        %m = arith.muli %i, %c5 : i64
        %v = arith.addi %m, %c3 : i64
        %b = arith.trunci %v : i64 to i8
        %p = llvm.getelementptr %wbuf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %p : i8, !llvm.ptr
      }
      %w = llvm.call @fs_write(%wn, %wfh, %c0, %wbuf, %c4096) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %rb = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %rn = llvm.call @fs_read(%wn, %wfh, %c0, %rb, %c4096) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %wr = llvm.call @fs_release(%wn, %wfh) : (i64, i64) -> i64
      %wa = llvm.call @fs_getattr(%wn, %attr) : (i64, !llvm.ptr) -> i64
      %wsz = layout.load %attr, @fs_attr_result::@size : !llvm.ptr -> i64
      %k5a = arith.cmpi eq, %w, %c4096 : i64
      %k5b = arith.cmpi eq, %rn, %c4096 : i64
      %k5c = func.call @pattern_ok(%rb, %c4096, %c5, %c3) : (!llvm.ptr, i64, i64, i64) -> i1
      %k5d = arith.cmpi eq, %wr, %c0 : i64
      %k5e = arith.cmpi eq, %wa, %c0 : i64
      %k5f = arith.cmpi eq, %wsz, %c4096 : i64
      %k5g = arith.andi %k5a, %k5b : i1
      %k5h = arith.andi %k5c, %k5d : i1
      %k5i = arith.andi %k5e, %k5f : i1
      %k5j = arith.andi %k5g, %k5h : i1
      %k5 = arith.andi %k5j, %k5i : i1
      %f5 = func.call @t_expect(%f4, %k5, %c5) : (i64, i1, i64) -> i64
      llvm.call @fs_forget(%wn, %c1) : (i64, i64) -> ()
      // A missing name is -ENOENT.
      %nm = llvm.mlir.addressof @n_missing : !llvm.ptr
      %miss = llvm.call @fs_lookup(%root, %nm) : (i64, !llvm.ptr) -> i64
      %k6 = arith.cmpi eq, %miss, %enoent : i64
      %f6 = func.call @t_expect(%f5, %k6, %c6) : (i64, i1, i64) -> i64
      llvm.call @free(%rb) : (!llvm.ptr) -> ()
      llvm.call @free(%wbuf) : (!llvm.ptr) -> ()
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%attr) : (!llvm.ptr) -> ()
      %failed = arith.cmpi ne, %f6, %c0 : i64
      scf.if %failed {
        %mf = llvm.mlir.addressof @msg_fail : !llvm.ptr
        llvm.call @puts(%mf) : (!llvm.ptr) -> ()
        llvm.call @putu64(%f6) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
      %v = arith.select %failed, %c1, %c0 : i64
      scf.yield %v : i64
    } else {
      %why = llvm.mlir.addressof @skip_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // One task of test_fs_mq: four rounds of LOOKUP, OPEN, READ of 1024
  // bytes of data.bin at offset 1024 (k + round) mod 16, RELEASE and FORGET,
  // the data checked against its pattern.  Returns the failed rounds.
  func.func private @fs_mq_work(%arg: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c1024 = arith.constant 1024 : i64
    %root = arith.constant 1 : i64
    %buf = llvm.call @alloc_zeroed(%c1024) : (i64) -> !llvm.ptr
    %nd = llvm.mlir.addressof @n_data : !llvm.ptr
    %bad = scf.for %round = %c0 to %c4 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %slot0 = arith.addi %k, %round : i64
      %slot = arith.andi %slot0, %c15 : i64
      %off = arith.muli %slot, %c1024 : i64
      %node = llvm.call @fs_lookup(%root, %nd) : (i64, !llvm.ptr) -> i64
      %found = arith.cmpi sgt, %node, %root : i64
      %ok = scf.if %found -> (i1) {
        %fh = llvm.call @fs_open(%node, %c0) : (i64, i64) -> i64
        %opened = arith.cmpi sge, %fh, %c0 : i64
        %good = scf.if %opened -> (i1) {
          %n = llvm.call @fs_read(%node, %fh, %off, %buf, %c1024) : (i64, i64, i64, !llvm.ptr, i64) -> i64
          %rel = llvm.call @fs_release(%node, %fh) : (i64, i64) -> i64
          %m = arith.muli %off, %c13 : i64
          %add = arith.addi %m, %c7 : i64
          %pat = func.call @pattern_ok(%buf, %c1024, %c13, %add) : (!llvm.ptr, i64, i64, i64) -> i1
          %full = arith.cmpi eq, %n, %c1024 : i64
          %relok = arith.cmpi eq, %rel, %c0 : i64
          %g0 = arith.andi %full, %relok : i1
          %g1 = arith.andi %g0, %pat : i1
          scf.yield %g1 : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        llvm.call @fs_forget(%node, %c1) : (i64, i64) -> ()
        scf.yield %good : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %x = arith.select %ok, %c0, %c1 : i64
      %b1 = arith.addi %b, %x : i64
      scf.yield %b1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %bad : i64
  }

  // FUSE requests from every CPU, each on its CPU's request queue
  // (test/virtio/mq.mlir checks; virtiofsd serves one request queue, so
  // in case fs every CPU maps to it).
  func.func @test_fs_mq() -> i64 attributes {test.cases = "fs,fs-dax"} {
    %run = func.call @mounted() : () -> i1
    %r = scf.if %run -> (i64) {
      %name = llvm.mlir.addressof @fs_name : !llvm.ptr
      %set = llvm.call @fs_queues() : () -> !llvm.ptr
      %fn = work.fn_addr @fs_mq_work
      %null = llvm.mlir.zero : !llvm.ptr
      %v = func.call @t_mq_run(%name, %set, %fn, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %why = llvm.mlir.addressof @skip_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // dax.bin through the window: 1 MiB reads of the whole file, its tail,
  // and reads across the 2 MiB chunk boundary after the window (2 slots)
  // has been cycled; then its first 4 MiB in one read (both chunks
  // mapped and copied in parallel, one slot each, nothing through READ,
  // which the case's check requires); every byte checked against
  // (7 i + 1) & 0xff.  Then 3 alternating rounds of the 4 MiB read in one
  // call (its two chunks in parallel) and as two 2 MiB reads one after
  // another (one chunk each, inline): prints the best of each.
  func.func @test_fs_dax() -> i64 attributes {test.cases = "fs-dax"} {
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
    %c100 = arith.constant 100 : i64
    %c4096 = arith.constant 4096 : i64
    %c5000 = arith.constant 5000 : i64
    %mib = arith.constant 1048576 : i64
    %cross = arith.constant 2096152 : i64
    %size = arith.constant 5244114 : i64
    %maxreq = arith.constant 40 : i64
    %root = arith.constant 1 : i64
    %run = func.call @mounted() : () -> i1
    %slots = llvm.call @fs_dax_slots() : () -> i64
    %two = arith.cmpi eq, %slots, %c2 : i64
    %f0 = func.call @t_expect(%c0, %run, %c1) : (i64, i1, i64) -> i64
    %f1 = func.call @t_expect(%f0, %two, %c2) : (i64, i1, i64) -> i64
    %go = arith.andi %run, %two : i1
    %r = scf.if %go -> (i64) {
      %asz = layout.size @fs_attr_result
      %attr = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
      %buf = llvm.call @alloc_zeroed(%mib) : (i64) -> !llvm.ptr
      %nd = llvm.mlir.addressof @n_dax : !llvm.ptr
      %node = llvm.call @fs_lookup(%root, %nd) : (i64, !llvm.ptr) -> i64
      %fh = llvm.call @fs_open(%node, %c0) : (i64, i64) -> i64
      %ga = llvm.call @fs_getattr(%node, %attr) : (i64, !llvm.ptr) -> i64
      %sz = layout.load %attr, @fs_attr_result::@size : !llvm.ptr -> i64
      %k3a = arith.cmpi sgt, %node, %root : i64
      %k3b = arith.cmpi sge, %fh, %c0 : i64
      %k3c = arith.cmpi eq, %sz, %size : i64
      %k3d = arith.andi %k3a, %k3b : i1
      %k3 = arith.andi %k3d, %k3c : i1
      %f3 = func.call @t_expect(%f1, %k3, %c3) : (i64, i1, i64) -> i64
      %q0 = llvm.call @fs_stat(%c0) : (i64) -> i64
      %m0 = llvm.call @fs_stat(%c3) : (i64) -> i64
      %u0 = llvm.call @fs_stat(%c4) : (i64) -> i64
      %b0 = llvm.call @fs_stat(%c6) : (i64) -> i64
      // The whole file, 1 MiB at a time.
      %bad = scf.for %i = %c0 to %c6 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %off = arith.muli %i, %mib : i64
        %left = arith.subi %size, %off : i64
        %want = arith.minui %left, %mib : i64
        %n = llvm.call @fs_read(%node, %fh, %off, %buf, %mib) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        %m = arith.muli %off, %c7 : i64
        %add = arith.addi %m, %c1 : i64
        %full = arith.cmpi eq, %n, %want : i64
        %pat = scf.if %full -> (i1) {
          %p = func.call @pattern_ok(%buf, %want, %c7, %add) : (!llvm.ptr, i64, i64, i64) -> i1
          scf.yield %p : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %x = arith.select %pat, %c0, %c1 : i64
        %b1 = arith.addi %b, %x : i64
        scf.yield %b1 : i64
      }
      %k4 = arith.cmpi eq, %bad, %c0 : i64
      %f4 = func.call @t_expect(%f3, %k4, %c4) : (i64, i1, i64) -> i64
      // The tail: a read past the end stops there.
      %toff = arith.subi %size, %c100 : i64
      %tn = llvm.call @fs_read(%node, %fh, %toff, %buf, %c4096) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %tm = arith.muli %toff, %c7 : i64
      %tadd = arith.addi %tm, %c1 : i64
      %tp = func.call @pattern_ok(%buf, %c100, %c7, %tadd) : (!llvm.ptr, i64, i64, i64) -> i1
      %k5a = arith.cmpi eq, %tn, %c100 : i64
      %k5 = arith.andi %k5a, %tp : i1
      %f5 = func.call @t_expect(%f4, %k5, %c5) : (i64, i1, i64) -> i64
      // Across the chunk 0 / chunk 1 boundary: chunk 0 is mapped again;
      // chunk 1 is a hit when its iteration pins it before chunk 0's
      // claim, else chunk 0's claim evicts it (least recently used) and
      // it is mapped again too.
      %cn = llvm.call @fs_read(%node, %fh, %cross, %buf, %c5000) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %cm = arith.muli %cross, %c7 : i64
      %cadd = arith.addi %cm, %c1 : i64
      %cp = func.call @pattern_ok(%buf, %c5000, %c7, %cadd) : (!llvm.ptr, i64, i64, i64) -> i1
      %k6a = arith.cmpi eq, %cn, %c5000 : i64
      %k6 = arith.andi %k6a, %cp : i1
      %f6 = func.call @t_expect(%f5, %k6, %c6) : (i64, i1, i64) -> i64
      // Mapped and evicted (chunks 0, 1, 2 and 0 again, each of the last
      // two evicting: at least 4 and 2, whichever boundary iteration goes
      // first), data moved by loads, few requests (READ would take at
      // least 81 of 64 KiB).
      %q1 = llvm.call @fs_stat(%c0) : (i64) -> i64
      %m1 = llvm.call @fs_stat(%c3) : (i64) -> i64
      %u1 = llvm.call @fs_stat(%c4) : (i64) -> i64
      %b1 = llvm.call @fs_stat(%c6) : (i64) -> i64
      %dq = arith.subi %q1, %q0 : i64
      %dm = arith.subi %m1, %m0 : i64
      %du = arith.subi %u1, %u0 : i64
      %db = arith.subi %b1, %b0 : i64
      %k7a = arith.cmpi uge, %dm, %c4 : i64
      %k7b = arith.cmpi uge, %du, %c2 : i64
      %k7c = arith.cmpi uge, %db, %size : i64
      %k7d = arith.cmpi ult, %dq, %maxreq : i64
      %k7e = arith.andi %k7a, %k7b : i1
      %k7f = arith.andi %k7c, %k7d : i1
      %k7 = arith.andi %k7e, %k7f : i1
      %f7 = func.call @t_expect(%f6, %k7, %c7) : (i64, i1, i64) -> i64
      %wlen = arith.constant 4194304 : i64
      %whole = llvm.call @alloc_zeroed(%wlen) : (i64) -> !llvm.ptr
      %wt0 = llvm.call @monotonic_ns() : () -> i64
      %wn = llvm.call @fs_read(%node, %fh, %c0, %whole, %wlen) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %wt1 = llvm.call @monotonic_ns() : () -> i64
      %wdt = arith.subi %wt1, %wt0 : i64
      %c1000 = arith.constant 1000 : i64
      %wus = arith.divui %wdt, %c1000 : i64
      %wm = llvm.mlir.addressof @msg_whole : !llvm.ptr
      llvm.call @puts(%wm) : (!llvm.ptr) -> ()
      llvm.call @putu64(%wus) : (i64) -> ()
      %wnl = arith.constant 10 : i8
      llvm.call @putc(%wnl) : (i8) -> ()
      %wp = func.call @pattern_ok(%whole, %wlen, %c7, %c1) : (!llvm.ptr, i64, i64, i64) -> i1
      %k9a = arith.cmpi eq, %wn, %wlen : i64
      %k9 = arith.andi %k9a, %wp : i1
      %f9 = func.call @t_expect(%f7, %k9, %c9) : (i64, i1, i64) -> i64
      // One call against two, both chunks mapped (best of 3 each).
      %c2mib = arith.constant 2097152 : i64
      %max = arith.constant 9223372036854775807 : i64
      %hp = llvm.getelementptr %whole[%c2mib] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bt:2 = scf.for %k = %c0 to %c3 step %c1 iter_args(%bp = %max, %bs = %max) -> (i64, i64) : i64 {
        %p0 = llvm.call @monotonic_ns() : () -> i64
        %pn = llvm.call @fs_read(%node, %fh, %c0, %whole, %wlen) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        %p1 = llvm.call @monotonic_ns() : () -> i64
        %sn0 = llvm.call @fs_read(%node, %fh, %c0, %whole, %c2mib) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        %sn1 = llvm.call @fs_read(%node, %fh, %c2mib, %hp, %c2mib) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        %p2 = llvm.call @monotonic_ns() : () -> i64
        %dp = arith.subi %p1, %p0 : i64
        %ds = arith.subi %p2, %p1 : i64
        %bp1 = arith.minui %bp, %dp : i64
        %bs1 = arith.minui %bs, %ds : i64
        scf.yield %bp1, %bs1 : i64, i64
      }
      %bpu = arith.divui %bt#0, %c1000 : i64
      %bsu = arith.divui %bt#1, %c1000 : i64
      %mpar = llvm.mlir.addressof @msg_dax_par : !llvm.ptr
      llvm.call @puts(%mpar) : (!llvm.ptr) -> ()
      llvm.call @putu64(%bpu) : (i64) -> ()
      %mser = llvm.mlir.addressof @msg_dax_ser : !llvm.ptr
      llvm.call @puts(%mser) : (!llvm.ptr) -> ()
      llvm.call @putu64(%bsu) : (i64) -> ()
      llvm.call @putc(%wnl) : (i8) -> ()
      llvm.call @free(%whole) : (!llvm.ptr) -> ()
      %rel = llvm.call @fs_release(%node, %fh) : (i64, i64) -> i64
      %k8 = arith.cmpi eq, %rel, %c0 : i64
      %f8 = func.call @t_expect(%f9, %k8, %c8) : (i64, i1, i64) -> i64
      llvm.call @fs_forget(%node, %c1) : (i64, i64) -> ()
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%attr) : (!llvm.ptr) -> ()
      scf.yield %f8 : i64
    } else {
      scf.yield %f1 : i64
    }
    %failed = arith.cmpi ne, %r, %c0 : i64
    scf.if %failed {
      %mf = llvm.mlir.addressof @msg_fail : !llvm.ptr
      llvm.call @puts(%mf) : (!llvm.ptr) -> ()
      llvm.call @putu64(%r) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return %r : i64
  }

  // Polls fs_getattr(node) every 10 ms, at most 5 s, until the size is
  // want; returns the last size (or error).
  func.func private @wait_size(%node: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c500 = arith.constant 500 : i64
    %ms10 = arith.constant 10000000 : i64
    %m1 = arith.constant -1 : i64
    %asz = layout.size @fs_attr_result
    %attr = llvm.alloca %asz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r:2 = scf.while (%i = %c0, %last = %m1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %c500 : i64
      %ne = arith.cmpi ne, %last, %want : i64
      %go = arith.andi %more, %ne : i1
      scf.condition(%go) %i, %last : i64, i64
    } do {
    ^bb0(%i0: i64, %l0: i64):
      %g = llvm.call @fs_getattr(%node, %attr) : (i64, !llvm.ptr) -> i64
      %sz = layout.load %attr, @fs_attr_result::@size : !llvm.ptr -> i64
      %ok = arith.cmpi eq, %g, %c0 : i64
      %v = arith.select %ok, %sz, %g : i64
      %done = arith.cmpi eq, %v, %want : i64
      scf.if %done {
      } else {
        %s = llvm.call @sleep_ns(%ms10) : (i64) -> i1
      }
      %i1 = arith.addi %i0, %c1 : i64
      scf.yield %i1, %v : i64, i64
    }
    return %r#1 : i64
  }

  // Polls fs_lookup(root, name) every 10 ms, at most 5 s, until it
  // returns something other than old; returns the last result (its
  // reference dropped).
  func.func private @wait_lookup(%name: !llvm.ptr, %old: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c500 = arith.constant 500 : i64
    %ms10 = arith.constant 10000000 : i64
    %root = arith.constant 1 : i64
    %r:2 = scf.while (%i = %c0, %last = %old) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %c500 : i64
      %same = arith.cmpi eq, %last, %old : i64
      %go = arith.andi %more, %same : i1
      scf.condition(%go) %i, %last : i64, i64
    } do {
    ^bb0(%i0: i64, %l0: i64):
      %n = llvm.call @fs_lookup(%root, %name) : (i64, !llvm.ptr) -> i64
      %held = arith.cmpi sge, %n, %c0 : i64
      scf.if %held {
        llvm.call @fs_forget(%n, %c1) : (i64, i64) -> ()
      }
      %same = arith.cmpi eq, %n, %old : i64
      scf.if %same {
        %s = llvm.call @sleep_ns(%ms10) : (i64) -> i1
      }
      %i1 = arith.addi %i0, %c1 : i64
      scf.yield %i1, %n : i64, i64
    }
    return %r#1 : i64
  }

  // Host-side changes reach the caches only through notifications: the
  // attributes (valid 3600 s) after an append, the dentry of an unlinked
  // and of a replaced name.  A cached dentry answers LOOKUP without a
  // request.
  func.func @test_fs_notify() -> i64 attributes {test.cases = "fs-dax"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c164 = arith.constant 164 : i64
    %root = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %run = func.call @mounted() : () -> i1
    %on = llvm.call @fs_notifications() : () -> i1
    %f0 = func.call @t_expect(%c0, %run, %c1) : (i64, i1, i64) -> i64
    %f1 = func.call @t_expect(%f0, %on, %c2) : (i64, i1, i64) -> i64
    %go = arith.andi %run, %on : i1
    %r = scf.if %go -> (i64) {
      %asz = layout.size @fs_attr_result
      %attr = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
      %nn = llvm.mlir.addressof @n_notes : !llvm.ptr
      %node = llvm.call @fs_lookup(%root, %nn) : (i64, !llvm.ptr) -> i64
      %g0 = llvm.call @fs_getattr(%node, %attr) : (i64, !llvm.ptr) -> i64
      %s0 = layout.load %attr, @fs_attr_result::@size : !llvm.ptr -> i64
      %h0 = llvm.call @fs_stat(%c1) : (i64) -> i64
      %g1 = llvm.call @fs_getattr(%node, %attr) : (i64, !llvm.ptr) -> i64
      %h1 = llvm.call @fs_stat(%c1) : (i64) -> i64
      %k3a = arith.cmpi sgt, %node, %root : i64
      %k3b = arith.cmpi eq, %s0, %c64 : i64
      %k3c = arith.cmpi ugt, %h1, %h0 : i64
      %k3d = arith.andi %k3a, %k3b : i1
      %k3 = arith.andi %k3d, %k3c : i1
      %f3 = func.call @t_expect(%f1, %k3, %c3) : (i64, i1, i64) -> i64
      // A second LOOKUP is a dentry cache hit: no request.
      %q0 = llvm.call @fs_stat(%c0) : (i64) -> i64
      %d0 = llvm.call @fs_stat(%c5) : (i64) -> i64
      %node2 = llvm.call @fs_lookup(%root, %nn) : (i64, !llvm.ptr) -> i64
      %q1 = llvm.call @fs_stat(%c0) : (i64) -> i64
      %d1 = llvm.call @fs_stat(%c5) : (i64) -> i64
      llvm.call @fs_forget(%node2, %c1) : (i64, i64) -> ()
      %k4a = arith.cmpi eq, %node2, %node : i64
      %k4b = arith.cmpi eq, %q1, %q0 : i64
      %dd = arith.subi %d1, %d0 : i64
      %k4c = arith.cmpi eq, %dd, %c1 : i64
      %k4d = arith.andi %k4a, %k4b : i1
      %k4 = arith.andi %k4d, %k4c : i1
      %f4 = func.call @t_expect(%f3, %k4, %c4) : (i64, i1, i64) -> i64
      // The host appends 100 bytes: FUSE_NOTIFY_INVAL_INODE.
      %n0 = llvm.call @fs_stat(%c2) : (i64) -> i64
      %ma = llvm.mlir.addressof @hc_append : !llvm.ptr
      llvm.call @puts(%ma) : (!llvm.ptr) -> ()
      %s1 = func.call @wait_size(%node, %c164) : (i64, i64) -> i64
      %n1 = llvm.call @fs_stat(%c2) : (i64) -> i64
      %k5a = arith.cmpi eq, %s1, %c164 : i64
      %k5b = arith.cmpi ugt, %n1, %n0 : i64
      %k5 = arith.andi %k5a, %k5b : i1
      %f5 = func.call @t_expect(%f4, %k5, %c5) : (i64, i1, i64) -> i64
      llvm.call @fs_forget(%node, %c1) : (i64, i64) -> ()
      // The host unlinks gone.txt: FUSE_NOTIFY_DELETE, then -ENOENT.
      %ng = llvm.mlir.addressof @n_gone : !llvm.ptr
      %gn = llvm.call @fs_lookup(%root, %ng) : (i64, !llvm.ptr) -> i64
      %mu = llvm.mlir.addressof @hc_unlink : !llvm.ptr
      llvm.call @puts(%mu) : (!llvm.ptr) -> ()
      %gl = func.call @wait_lookup(%ng, %gn) : (!llvm.ptr, i64) -> i64
      %k6a = arith.cmpi sgt, %gn, %root : i64
      %k6b = arith.cmpi eq, %gl, %enoent : i64
      %k6 = arith.andi %k6a, %k6b : i1
      %f6 = func.call @t_expect(%f5, %k6, %c6) : (i64, i1, i64) -> i64
      %gheld = arith.cmpi sgt, %gn, %root : i64
      scf.if %gheld {
        llvm.call @fs_forget(%gn, %c1) : (i64, i64) -> ()
      }
      // The host replaces swap.txt: FUSE_NOTIFY_INVAL_ENTRY, then the new
      // node.
      %ns = llvm.mlir.addressof @n_swap : !llvm.ptr
      %sn = llvm.call @fs_lookup(%root, %ns) : (i64, !llvm.ptr) -> i64
      %mr = llvm.mlir.addressof @hc_replace : !llvm.ptr
      llvm.call @puts(%mr) : (!llvm.ptr) -> ()
      %sl = func.call @wait_lookup(%ns, %sn) : (!llvm.ptr, i64) -> i64
      %k7a = arith.cmpi sgt, %sn, %root : i64
      %k7b = arith.cmpi sgt, %sl, %root : i64
      %k7c = arith.cmpi ne, %sl, %sn : i64
      %k7d = arith.andi %k7a, %k7b : i1
      %k7 = arith.andi %k7d, %k7c : i1
      %f7 = func.call @t_expect(%f6, %k7, %c7) : (i64, i1, i64) -> i64
      %sheld = arith.cmpi sgt, %sn, %root : i64
      scf.if %sheld {
        llvm.call @fs_forget(%sn, %c1) : (i64, i64) -> ()
      }
      llvm.call @free(%attr) : (!llvm.ptr) -> ()
      scf.yield %f7 : i64
    } else {
      scf.yield %f1 : i64
    }
    %failed = arith.cmpi ne, %r, %c0 : i64
    scf.if %failed {
      %mf = llvm.mlir.addressof @msg_fail : !llvm.ptr
      llvm.call @puts(%mf) : (!llvm.ptr) -> ()
      llvm.call @putu64(%r) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return %r : i64
  }

  func.func @test_fs_parallel_rw() -> i64 attributes {test.cases = "fs"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c11 = arith.constant 11 : i64
    %k1000 = arith.constant 1000 : i64
    %rdwr = arith.constant 2 : i64
    %size = arith.constant 3145728 : i64
    %root = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %run = func.call @mounted() : () -> i1
    %r = scf.if %run -> (i64) {
      %nb = llvm.mlir.addressof @n_big : !llvm.ptr
      %node = llvm.call @fs_lookup(%root, %nb) : (i64, !llvm.ptr) -> i64
      %fh = llvm.call @fs_open(%node, %rdwr) : (i64, i64) -> i64
      %k0 = arith.cmpi sge, %fh, %c0 : i64
      %f0 = func.call @t_expect(%c0, %k0, %c1) : (i64, i1, i64) -> i64
      %src = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
      %got = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
      %ref = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %size step %c1 : i64 {
        %m = arith.muli %i, %c11 : i64
        %v = arith.addi %m, %c5 : i64
        %b = arith.trunci %v : i64 to i8
        %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %p : i8, !llvm.ptr
      }
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %w = llvm.call @fs_write(%node, %fh, %c0, %src, %size) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %n = llvm.call @fs_read(%node, %fh, %c0, %got, %size) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %chunk = llvm.call @fs_max_write() : () -> i64
      %serial = scf.for %o = %c0 to %size step %chunk iter_args(%acc = %c0) -> (i64) : i64 {
        %rest = arith.subi %size, %o : i64
        %len = arith.minui %rest, %chunk : i64
        %dst = llvm.getelementptr %ref[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = llvm.call @fs_read(%node, %fh, %o, %dst, %len) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        %a = arith.addi %acc, %x : i64
        scf.yield %a : i64
      }
      %t3 = llvm.call @monotonic_ns() : () -> i64
      %rel = llvm.call @fs_release(%node, %fh) : (i64, i64) -> i64
      llvm.call @fs_forget(%node, %c1) : (i64, i64) -> ()
      %k1 = arith.cmpi eq, %w, %size : i64
      %f1 = func.call @t_expect(%f0, %k1, %c2) : (i64, i1, i64) -> i64
      %k2a = arith.cmpi eq, %n, %size : i64
      %d1 = llvm.call @memcmp(%got, %src, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %k2b = arith.cmpi eq, %d1, %z32 : i32
      %k2 = arith.andi %k2a, %k2b : i1
      %f2 = func.call @t_expect(%f1, %k2, %c3) : (i64, i1, i64) -> i64
      %k3a = arith.cmpi eq, %serial, %size : i64
      %d2 = llvm.call @memcmp(%got, %ref, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %k3b = arith.cmpi eq, %d2, %z32 : i32
      %k3 = arith.andi %k3a, %k3b : i1
      %f3 = func.call @t_expect(%f2, %k3, %c4) : (i64, i1, i64) -> i64
      %cm1 = arith.subi %chunk, %c1 : i64
      %l1 = arith.addi %size, %cm1 : i64
      %nk = arith.divui %l1, %chunk : i64
      %m0 = llvm.mlir.addressof @m_par : !llvm.ptr
      llvm.call @puts(%m0) : (!llvm.ptr) -> ()
      llvm.call @putu64(%nk) : (i64) -> ()
      %m1 = llvm.mlir.addressof @m_par_w : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      %dw = arith.subi %t1, %t0 : i64
      %uw = arith.divui %dw, %k1000 : i64
      llvm.call @putu64(%uw) : (i64) -> ()
      %m2 = llvm.mlir.addressof @m_par_r : !llvm.ptr
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      %dr = arith.subi %t2, %t1 : i64
      %ur = arith.divui %dr, %k1000 : i64
      llvm.call @putu64(%ur) : (i64) -> ()
      %m3 = llvm.mlir.addressof @m_par_s : !llvm.ptr
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      %ds = arith.subi %t3, %t2 : i64
      %us = arith.divui %ds, %k1000 : i64
      llvm.call @putu64(%us) : (i64) -> ()
      %m4 = llvm.mlir.addressof @m_us : !llvm.ptr
      llvm.call @puts(%m4) : (!llvm.ptr) -> ()
      llvm.call @free(%src) : (!llvm.ptr) -> ()
      llvm.call @free(%got) : (!llvm.ptr) -> ()
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      scf.yield %f3 : i64
    } else {
      %why = llvm.mlir.addressof @skip_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
