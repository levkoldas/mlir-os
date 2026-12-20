// virtio/pmem.mlir against the device of tools/verify.sh case pmem (2 MiB
// file-backed region; tools/pmem_verify.py then checks the backing file).
// Skips without touching anything when no pmem device is present.
//
// test_pmem_region: region mapping, DAX stores through pmem_get pointers
//   made durable with pmem_writeback + FLUSH, bounds (no pointer, no reference).
// test_pmem_persist_par (case pmem): a 1984 KiB range persisted by the
//   striped parallel path, checked in the backing file, and its bench.
// test_pmem_remove_refs (after test_pmem_region): removal against a held
//   reference.  device_remove runs in its own task while the test holds a
//   pmem_get pointer: the device is unpublished at once (pmem_size 0, a
//   new pmem_get null) but the removal does not return while the reference
//   is held, and the pointer still reads the region; after pmem_put it
//   returns 0 and the region is unmapped (paging_translate of the old
//   pointer: -1, so it faults instead of reaching the region); a probe
//   maps the region again and the same word reads back.  Failure codes name
//   the step.
module {
  llvm.func @pmem_size() -> i64
  llvm.func @pmem_get(i64, i64) -> !llvm.ptr
  llvm.func @pmem_put()
  llvm.func @pmem_writeback(!llvm.ptr, i64)
  llvm.func @pmem_flush() -> i64
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @pci_virtio_type(!llvm.ptr) -> i64
  llvm.func @device_remove(!llvm.ptr) -> i64
  llvm.func @device_probe(!llvm.ptr) -> i64
  llvm.func @paging_translate(i64) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @t_skip(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @skip_none("pmem: no device\00") {addr_space = 0 : i32}
  // Set by the removal task once device_remove returned.
  llvm.mlir.global internal @rm_done(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @m_bench("bench: pmem persist \00")
  llvm.mlir.global internal constant @m_bench_b(" KiB clwb \00")
  llvm.mlir.global internal constant @m_bench_c(" -> pmem_writeback \00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  // Drops the reference of a pmem_get pointer (none for null).
  func.func private @put_if(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %got = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %got {
      llvm.call @pmem_put() : () -> ()
    }
    return
  }

  // Region mapping, DAX stores made durable with persist + FLUSH, bounds.
  func.func @test_pmem_region() -> i64 attributes {test.cases = "pmem,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c4096 = arith.constant 4096 : i64
    %c2m = arith.constant 2097152 : i64
    // Little-endian bytes "EMP0GNIR" of the guest's u64 "RING0PME"
    // (tools/pmem_verify.py).
    %magic = arith.constant 5929356452070182213 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %size = llvm.call @pmem_size() : () -> i64
    %none = arith.cmpi eq, %size, %c0 : i64
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @skip_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %k1 = arith.cmpi eq, %size, %c2m : i64
      %p0 = llvm.call @pmem_get(%c0, %c8) : (i64, i64) -> !llvm.ptr
      %pg = llvm.call @pmem_get(%c4096, %c4096) : (i64, i64) -> !llvm.ptr
      %k2a = llvm.icmp "ne" %p0, %null : !llvm.ptr
      %k2b = llvm.icmp "ne" %pg, %null : !llvm.ptr
      %k2 = arith.andi %k2a, %k2b : i1
      %res = scf.if %k2 -> (i64) {
        // A page of pattern at offset 4096, then the magic at 0.
        scf.for %i = %c0 to %c4096 step %c1 : i64 {
          %p = llvm.getelementptr %pg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = arith.trunci %i : i64 to i8
          llvm.store %v, %p : i8, !llvm.ptr
        }
        llvm.call @pmem_writeback(%pg, %c4096) : (!llvm.ptr, i64) -> ()
        %e1 = llvm.call @pmem_flush() : () -> i64
        llvm.store %magic, %p0 : i64, !llvm.ptr
        llvm.call @pmem_writeback(%p0, %c8) : (!llvm.ptr, i64) -> ()
        %e2 = llvm.call @pmem_flush() : () -> i64
        %k3a = arith.cmpi eq, %e1, %c0 : i64
        %k3b = arith.cmpi eq, %e2, %c0 : i64
        %k3 = arith.andi %k3a, %k3b : i1
        %back = llvm.load %p0 : !llvm.ptr -> i64
        %k4 = arith.cmpi eq, %back, %magic : i64
        %a0 = arith.andi %k1, %k3 : i1
        %a1 = arith.andi %a0, %k4 : i1
        %v = arith.select %a1, %c0, %c1 : i64
        scf.yield %v : i64
      } else {
        scf.yield %c1 : i64
      }
      func.call @put_if(%p0) : (!llvm.ptr) -> ()
      func.call @put_if(%pg) : (!llvm.ptr) -> ()
      // Outside the region (or wrapping around): no pointer.
      %out1 = llvm.call @pmem_get(%size, %c1) : (i64, i64) -> !llvm.ptr
      %last = arith.subi %size, %c8 : i64
      %in1 = llvm.call @pmem_get(%last, %c8) : (i64, i64) -> !llvm.ptr
      %wrap = arith.constant -8 : i64
      %out2 = llvm.call @pmem_get(%wrap, %c4096) : (i64, i64) -> !llvm.ptr
      %k5a = llvm.icmp "eq" %out1, %null : !llvm.ptr
      %k5b = llvm.icmp "ne" %in1, %null : !llvm.ptr
      %k5c = llvm.icmp "eq" %out2, %null : !llvm.ptr
      func.call @put_if(%out1) : (!llvm.ptr) -> ()
      func.call @put_if(%in1) : (!llvm.ptr) -> ()
      func.call @put_if(%out2) : (!llvm.ptr) -> ()
      %b0 = arith.andi %k5a, %k5b : i1
      %b1 = arith.andi %b0, %k5c : i1
      %bv = arith.select %b1, %c0, %c1 : i64
      %ok = arith.cmpi eq, %res, %c0 : i64
      %v = arith.select %ok, %bv, %res : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Serial reference of pmem_writeback plus its SFENCE: CLWB of every line.
  func.func private @wb_serial(%p: !llvm.ptr, %n: i64) {
    %c64 = arith.constant 64 : i64
    %m64 = arith.constant -64 : i64
    %a = llvm.ptrtoint %p : !llvm.ptr to i64
    %first = arith.andi %a, %m64 : i64
    %end = arith.addi %a, %n : i64
    scf.for %line = %first to %end step %c64 : i64 {
      %lp = llvm.inttoptr %line : i64 to !llvm.ptr
      native.clwb %lp
    }
    io.device_fence store_store persistent
    return
  }

  // pmem_writeback above PMEM_PERSIST_PAR_MIN (its striped parallel path):
  // the pattern byte (j * 7 + 3) & 255 at every region offset j in [64 KiB,
  // 2 MiB), written back in one call and flushed; tools/pmem_verify.py
  // checks the backing file holds it.  Then the measurement behind the
  // cutoff, best of 3 rounds per size on freshly dirtied heap lines (CLWB
  // costs the same on any write-back memory): "bench: pmem persist <KiB>
  // KiB clwb <cycles> -> pmem_writeback <cycles>" (each with its SFENCE).
  func.func @test_pmem_persist_par() -> i64 attributes {test.cases = "pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %lo = arith.constant 65536 : i64
    %len = arith.constant 2031616 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %size = llvm.call @pmem_size() : () -> i64
    %none = arith.cmpi eq, %size, %c0 : i64
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @skip_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %p = llvm.call @pmem_get(%lo, %len) : (i64, i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %p, %null : !llvm.ptr
      %a0 = func.call @t_expect(%c0, %got, %c1) : (i64, i1, i64) -> i64
      %a2 = scf.if %got -> (i64) {
        scf.for %i = %c0 to %len step %c1 : i64 {
          %j = arith.addi %i, %lo : i64
          %j7 = arith.muli %j, %c7 : i64
          %v = arith.addi %j7, %c3 : i64
          %b = arith.trunci %v : i64 to i8
          %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %b, %q : i8, !llvm.ptr
        }
        llvm.call @pmem_writeback(%p, %len) : (!llvm.ptr, i64) -> ()
        %e = llvm.call @pmem_flush() : () -> i64
        llvm.call @pmem_put() : () -> ()
        %a1 = func.call @t_expect_eq(%a0, %e, %c0, %c2) : (i64, i64, i64, i64) -> i64
        scf.yield %a1 : i64
      } else {
        scf.yield %a0 : i64
      }
      // Bench: 64 KiB .. 16 MiB in steps of 4x.
      %cap = arith.constant 16777216 : i64
      %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %bok = llvm.icmp "ne" %buf, %null : !llvm.ptr
      %a3 = func.call @t_expect(%a2, %bok, %c3) : (i64, i1, i64) -> i64
      scf.if %bok {
        %max = arith.constant -1 : i64
        %c4 = arith.constant 4 : i64
        scf.for %k = %c0 to %c4 step %c1 : i64 {
          %k2 = arith.muli %k, %c2 : i64
          %n = arith.shli %lo, %k2 : i64
          %m:2 = scf.for %rd = %c0 to %c3 step %c1 iter_args(%s = %max, %q = %max) -> (i64, i64) : i64 {
            %r8 = arith.trunci %rd : i64 to i8
            %f0 = llvm.call @memset(%buf, %r8, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
            %t0 = native.rdtsc
            func.call @wb_serial(%buf, %n) : (!llvm.ptr, i64) -> ()
            %t1 = native.rdtsc
            %f1 = llvm.call @memset(%buf, %r8, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
            %t2 = native.rdtsc
            llvm.call @pmem_writeback(%buf, %n) : (!llvm.ptr, i64) -> ()
            io.device_fence store_store persistent
            %t3 = native.rdtsc
            %d0 = arith.subi %t1, %t0 : i64
            %d1 = arith.subi %t3, %t2 : i64
            %s1 = arith.minui %s, %d0 : i64
            %q1 = arith.minui %q, %d1 : i64
            scf.yield %s1, %q1 : i64, i64
          }
          %ma = llvm.mlir.addressof @m_bench : !llvm.ptr
          llvm.call @puts(%ma) : (!llvm.ptr) -> ()
          %kib = arith.shrui %n, %c10 : i64
          llvm.call @putu64(%kib) : (i64) -> ()
          %mb = llvm.mlir.addressof @m_bench_b : !llvm.ptr
          llvm.call @puts(%mb) : (!llvm.ptr) -> ()
          llvm.call @putu64(%m#0) : (i64) -> ()
          %mc = llvm.mlir.addressof @m_bench_c : !llvm.ptr
          llvm.call @puts(%mc) : (!llvm.ptr) -> ()
          llvm.call @putu64(%m#1) : (i64) -> ()
          %nl = arith.constant 10 : i8
          llvm.call @putc(%nl) : (i8) -> ()
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
      }
      scf.yield %a3 : i64
    }
    return %r : i64
  }

  // The removal task: device_remove(pci), then the done flag.
  func.func private @remover(%pci: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %rm = llvm.call @device_remove(%pci) : (!llvm.ptr) -> i64
    %g = llvm.mlir.addressof @rm_done : !llvm.ptr
    llvm.store %c1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %rm : i64
  }

  // The first live pmem function (virtio id 27), null without one.
  func.func private @find_pmem() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c27 = arith.constant 27 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @pci_dev_count() : () -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %ty = llvm.call @pci_virtio_type(%d) : (!llvm.ptr) -> i64
      %g = layout.load %d, @pci::@gone atomic acquire : !llvm.ptr -> i64
      %same = arith.cmpi eq, %ty, %c27 : i64
      %live = arith.cmpi eq, %g, %c0 : i64
      %none = llvm.icmp "eq" %acc, %null : !llvm.ptr
      %a = arith.andi %same, %live : i1
      %take = arith.andi %a, %none : i1
      %x = llvm.select %take, %d, %acc : i1, !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @test_pmem_remove_refs() -> i64 attributes {test.cases = "pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %ms = arith.constant 1000000 : i64
    %c2000 = arith.constant 2000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find_pmem() : () -> !llvm.ptr
    %nodev = llvm.icmp "eq" %pci, %null : !llvm.ptr
    %p = llvm.call @pmem_get(%c0, %c8) : (i64, i64) -> !llvm.ptr
    %noref = llvm.icmp "eq" %p, %null : !llvm.ptr
    %skip = arith.ori %nodev, %noref : i1
    %r = scf.if %skip -> (i64) {
      func.call @put_if(%p) : (!llvm.ptr) -> ()
      %why = llvm.mlir.addressof @skip_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %va = llvm.ptrtoint %p : !llvm.ptr to i64
      %w0 = llvm.load %p : !llvm.ptr -> i64
      %gd = llvm.mlir.addressof @rm_done : !llvm.ptr
      llvm.store %c0, %gd atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %t = work.spawn @remover(%pci) io
      %spawned = llvm.icmp "ne" %t, %null : !llvm.ptr
      %a1 = func.call @t_expect(%c0, %spawned, %c1) : (i64, i1, i64) -> i64
      %a9 = scf.if %spawned -> (i64) {
        // Wait (at most 2 s) for the removal to unpublish the device.
        %waited = scf.while (%i = %c0) : (i64) -> i64 {
          %z = llvm.call @pmem_size() : () -> i64
          %up = arith.cmpi ne, %z, %c0 : i64
          %more = arith.cmpi ult, %i, %c2000 : i64
          %go = arith.andi %up, %more : i1
          scf.condition(%go) %i : i64
        } do {
        ^bb0(%i: i64):
          %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
          %i1 = arith.addi %i, %c1 : i64
          scf.yield %i1 : i64
        }
        %z1 = llvm.call @pmem_size() : () -> i64
        %s2 = arith.constant 2 : i64
        %a2 = func.call @t_expect_eq(%a1, %z1, %c0, %s2) : (i64, i64, i64, i64) -> i64
        // Unpublished, yet the removal waits for the reference.
        %sl = arith.constant 50000000 : i64
        %sx = llvm.call @sleep_ns(%sl) : (i64) -> i1
        %done = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %s3 = arith.constant 3 : i64
        %a3 = func.call @t_expect_eq(%a2, %done, %c0, %s3) : (i64, i64, i64, i64) -> i64
        %q = llvm.call @pmem_get(%c0, %c8) : (i64, i64) -> !llvm.ptr
        %qn = llvm.icmp "eq" %q, %null : !llvm.ptr
        func.call @put_if(%q) : (!llvm.ptr) -> ()
        %s4 = arith.constant 4 : i64
        %a4 = func.call @t_expect(%a3, %qn, %s4) : (i64, i1, i64) -> i64
        %w1 = llvm.load %p : !llvm.ptr -> i64
        %s5 = arith.constant 5 : i64
        %a5 = func.call @t_expect_eq(%a4, %w1, %w0, %s5) : (i64, i64, i64, i64) -> i64
        llvm.call @pmem_put() : () -> ()
        %rm = work.join %t
        %s6 = arith.constant 6 : i64
        %a6 = func.call @t_expect_eq(%a5, %rm, %c0, %s6) : (i64, i64, i64, i64) -> i64
        // The old pointer no longer maps.
        %tr = llvm.call @paging_translate(%va) : (i64) -> i64
        %s7 = arith.constant 7 : i64
        %a7 = func.call @t_expect_eq(%a6, %tr, %m1, %s7) : (i64, i64, i64, i64) -> i64
        %pr = llvm.call @device_probe(%pci) : (!llvm.ptr) -> i64
        %s8 = arith.constant 8 : i64
        %a8 = func.call @t_expect_eq(%a7, %pr, %c0, %s8) : (i64, i64, i64, i64) -> i64
        %p2 = llvm.call @pmem_get(%c0, %c8) : (i64, i64) -> !llvm.ptr
        %got = llvm.icmp "ne" %p2, %null : !llvm.ptr
        %w2 = scf.if %got -> (i64) {
          %x = llvm.load %p2 : !llvm.ptr -> i64
          llvm.call @pmem_put() : () -> ()
          scf.yield %x : i64
        } else {
          %f = arith.addi %w0, %c1 : i64
          scf.yield %f : i64
        }
        %s9 = arith.constant 9 : i64
        %a9v = func.call @t_expect_eq(%a8, %w2, %w0, %s9) : (i64, i64, i64, i64) -> i64
        scf.yield %a9v : i64
      } else {
        llvm.call @pmem_put() : () -> ()
        scf.yield %a1 : i64
      }
      scf.yield %a9 : i64
    }
    return %r : i64
  }
}
