// VT-d invalidation (io/vtd_inv.mlir): queued and register-based
// invalidation of context, IOTLB, page-selective and interrupt entry
// caches, and write-buffer flushing.
//
// Invalidation (Ch. 6): the queued invalidation interface (§6.5.2: one
// 4 KiB queue, 128-bit descriptors, 256-bit in scalable mode) carries
// context-cache, IOTLB, PASID-cache, PASID-based IOTLB and interrupt entry
// cache invalidations.  Without ECAP.QI the register-based interface
// (CCMD, IVA and IOTLB registers, §6.5.1) is used for context and IOTLB
// invalidation, and interrupt remapping stays off.  vtd_flush invalidates a
// range of one domain page-selectively (§6.5.2.3 IOTLB, §6.5.2.4
// PASID-based IOTLB in scalable mode): the smallest naturally aligned
// power-of-two block of pages covering the range, address mask AM; when
// CAP.PSI is 0 or AM would exceed CAP.MAMV the whole domain is
// invalidated.  Drain bits follow CAP.DRD/DWD.
//
// Concurrent submission (the scheme of Linux's qi_submit_sync,
// drivers/iommu/intel/dmar.c: desc_status[] per queue slot, the queue lock
// dropped while the submitter polls).  Every queue slot has a 32-bit status
// word (@vtd_unit::@iq_status: FREE 0, IN_USE 1, DONE 2).  A submission
// runs with interrupts disabled throughout (so no submission from an
// interrupt on its CPU can wait behind it) and takes the queue lock only
// to retire finished slots from the
// oldest on, wait for room (1 s), write its n descriptors and an
// invalidation wait descriptor whose status write (SW, data DONE) targets
// the wait slot's own status word, and advance IQT; it then polls that word
// without the lock, so submitters on different CPUs overlap their device
// latency instead of queueing behind one lock holder's wait.  Its slots are marked DONE when its
// wait completed (descriptors complete in queue order) and are retired by
// the next submission.  An invalidation queue error (FSTS.IQE: the
// descriptor at IQH was rejected and fetching stopped) is handled, under
// the lock, by the submitter whose slots contain IQH: the rejected
// descriptor becomes a wait descriptor without status write (a no-op),
// IQE is cleared and that submission fails with -EIO; the others keep
// polling.  A wait that does not complete in 1 s fails with -ETIMEDOUT.
// One slot stays unused (IQT never reaches IQH).  Cost per submission
// O(n) under the lock plus the device latency outside it; O(slots)
// retirement amortised O(1).
//
// Domain-wide IOTLB flushes coalesce by flush generation (vtd_flush with
// length 0; the flush-queue counters of Linux iova_fq, applied to the
// invalidation itself): a caller needs a flush that started after it
// arrived (generation fl_start + 1 seen at entry); one caller at a time
// (@vtd_domain::@fl_busy) issues the invalidation as generation s =
// ++fl_start and publishes fl_done = s when it completed; a caller that
// finds fl_done at its generation returns without issuing one.  N
// concurrent flushes of a domain thus cost at most two invalidations.
// vtd_unit_info keys 10 (domain flushes issued) and 11 (domain flushes
// served by another caller's) count them.
//
// Measured (test_vtd_qi_parallel, verify.sh iommu, QEMU intel-iommu under
// KVM; QEMU processes the queue in the IQT write exit):
// two runs of 4 CPUs x 1000 page-selective invalidations against one
// task doing all 4000: host load ~120: 1.11 ms per invalidation in
// aggregate against 2.16 ms (1.95x the throughput); host load ~60:
// 0.51 ms against 0.22 ms (0.43x: QEMU's intel-iommu handles every IQT
// write under its global lock, so concurrent submitters only queue
// there; the gain is that no guest CPU holds the queue lock or spins
// with it while the device works).  4 x 1000 concurrent domain-wide
// flushes issued 3914 and 3868 invalidations (86 and 132 requests served
// by a concurrent one).
module {
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  func.func private @vtd_mset(i64, i64)
  func.func private @vtd_r32(!llvm.ptr, i64) -> i64
  func.func private @vtd_w32(!llvm.ptr, i64, i64)
  func.func private @vtd_r64(!llvm.ptr, i64) -> i64
  func.func private @vtd_w64(!llvm.ptr, i64, i64)
  func.func private @vtd_nl()
  func.func private @vtd_poll(!llvm.ptr, i64, i1, i64, i64) -> i1
  func.func private @vtd_gcmd_once(!llvm.ptr, i64, i1) -> i64

  llvm.mlir.global internal constant @m_iqe("vtd: invalidation queue error, unit \00")

  //===-- invalidation (Ch. 6) ------------------------------------------===//

  // Stores descriptor {lo, hi} (zero-extended to the unit's descriptor
  // size) at queue offset off.
  func.func private @qi_put(%u: !llvm.ptr, %off: i64, %lo: i64, %hi: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %iq = layout.load %u, @vtd_unit::@iq : !llvm.ptr -> i64
    %dsz = layout.load %u, @vtd_unit::@dsz : !llvm.ptr -> i64
    %d = arith.addi %iq, %off : i64
    %d8 = arith.addi %d, %c8 : i64
    func.call @vtd_mset(%d8, %hi) : (i64, i64) -> ()
    %wide = arith.cmpi eq, %dsz, %c32 : i64
    scf.if %wide {
      %d16 = arith.addi %d, %c16 : i64
      %d24 = arith.addi %d, %c24 : i64
      func.call @vtd_mset(%d16, %c0) : (i64, i64) -> ()
      func.call @vtd_mset(%d24, %c0) : (i64, i64) -> ()
    }
    func.call @vtd_mset(%d, %lo) : (i64, i64) -> ()
    return
  }

  // Queue slots of unit u (4 KiB / descriptor size: 256 or 128).
  func.func private @qslots(%u: !llvm.ptr) -> i64 {
    %c4096 = arith.constant 4096 : i64
    %dsz = layout.load %u, @vtd_unit::@dsz : !llvm.ptr -> i64
    %n = arith.divui %c4096, %dsz : i64
    return %n : i64
  }

  // Status word of queue slot s.
  func.func private @qstat(%u: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %st = layout.load %u, @vtd_unit::@iq_status : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %st[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    return %p : !llvm.ptr
  }

  // Retires the finished slots from the oldest on (iq_lock held): DONE
  // slots become FREE until the first one still in use or the tail.
  func.func private @qi_retire(%u: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %done = arith.constant 2 : i32
    %free32 = arith.constant 0 : i32
    %n = func.call @qslots(%u) : (!llvm.ptr) -> i64
    %nm = arith.subi %n, %c1 : i64
    %dsz = layout.load %u, @vtd_unit::@dsz : !llvm.ptr -> i64
    %tail = layout.load %u, @vtd_unit::@iq_tail : !llvm.ptr -> i64
    %ts = arith.divui %tail, %dsz : i64
    %h0 = layout.load %u, @vtd_unit::@iq_fhead : !llvm.ptr -> i64
    %f0 = layout.load %u, @vtd_unit::@iq_free : !llvm.ptr -> i64
    %w:2 = scf.while (%h = %h0, %f = %f0) : (i64, i64) -> (i64, i64) {
      %pend = arith.cmpi ne, %h, %ts : i64
      %go = scf.if %pend -> (i1) {
        %p = func.call @qstat(%u, %h) : (!llvm.ptr, i64) -> !llvm.ptr
        %s = llvm.load %p atomic acquire {alignment = 4 : i64} : !llvm.ptr -> i32
        %d = arith.cmpi eq, %s, %done : i32
        scf.yield %d : i1
      } else {
        scf.yield %pend : i1
      }
      scf.condition(%go) %h, %f : i64, i64
    } do {
    ^bb0(%h2: i64, %f2: i64):
      %p = func.call @qstat(%u, %h2) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %free32, %p atomic monotonic {alignment = 4 : i64} : i32, !llvm.ptr
      %h3 = arith.addi %h2, %c1 : i64
      %h4 = arith.andi %h3, %nm : i64
      %f3 = arith.addi %f2, %c1 : i64
      scf.yield %h4, %f3 : i64, i64
    }
    layout.store %w#0, %u, @vtd_unit::@iq_fhead : i64, !llvm.ptr
    layout.store %w#1, %u, @vtd_unit::@iq_free : i64, !llvm.ptr
    return
  }

  // Invalidation queue error check of the submission occupying slots
  // [first, ws] (ring order): when FSTS.IQE is set and IQH lies in them,
  // the rejected descriptor at IQH becomes a wait descriptor without status
  // write, IQE is cleared and true is returned.
  func.func private @qi_fault(%u: !llvm.ptr, %first: i64, %ws: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c52 = arith.constant 52 : i64
    %c128 = arith.constant 128 : i64
    %hmask = arith.constant 4080 : i64
    %false = arith.constant false
    %lk = layout.addr %u, @vtd_unit::@iq_lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %fs = func.call @vtd_r32(%u, %c52) : (!llvm.ptr, i64) -> i64
    %iqeb = arith.andi %fs, %c16 : i64
    %iqe = arith.cmpi ne, %iqeb, %c0 : i64
    %ours = scf.if %iqe -> (i1) {
      %n = func.call @qslots(%u) : (!llvm.ptr) -> i64
      %nm = arith.subi %n, %c1 : i64
      %dsz = layout.load %u, @vtd_unit::@dsz : !llvm.ptr -> i64
      %h0 = func.call @vtd_r64(%u, %c128) : (!llvm.ptr, i64) -> i64
      %h = arith.andi %h0, %hmask : i64
      %hs = arith.divui %h, %dsz : i64
      %dh0 = arith.subi %hs, %first : i64
      %dh = arith.andi %dh0, %nm : i64
      %dw0 = arith.subi %ws, %first : i64
      %dw = arith.andi %dw0, %nm : i64
      %mine = arith.cmpi ule, %dh, %dw : i64
      scf.if %mine {
        func.call @qi_put(%u, %h, %c5, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @vtd_w32(%u, %c52, %c16) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %mine : i1
    } else {
      scf.yield %false : i1
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    scf.if %ours {
      %m = llvm.mlir.addressof @m_iqe : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %ix = layout.load %u, @vtd_unit::@index : !llvm.ptr -> i64
      llvm.call @putu64(%ix) : (i64) -> ()
      func.call @vtd_nl() : () -> ()
    }
    return %ours : i1
  }

  // Submits the n descriptors ds[0..n) ({lo, hi} pairs) followed by an
  // invalidation wait descriptor with status write and polls its status
  // word without the queue lock (header).  0 | -EIO (queue error) |
  // -ETIMEDOUT.
  func.func private @qi_n(%u: !llvm.ptr, %ds: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c52 = arith.constant 52 : i64
    %c136 = arith.constant 136 : i64
    %qmask = arith.constant 4095 : i64
    %sec = arith.constant 1000000000 : i64
    %eio = arith.constant -5 : i64
    %etime = arith.constant -110 : i64
    %true = arith.constant true
    %false = arith.constant false
    %inuse = arith.constant 1 : i32
    %done32 = arith.constant 2 : i32
    // Invalidation wait: type 5, SW (bit 5), status data DONE (bits 63:32).
    %wlo = arith.constant 8589934629 : i64
    %lk = layout.addr %u, @vtd_unit::@iq_lock : !llvm.ptr
    %need = arith.addi %n, %c1 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl0 = arith.addi %t0, %sec : i64
    // Room for the n descriptors and the wait descriptor (1 s).
    // Interrupts stay disabled for the whole submission (as Linux's
    // qi_submit_sync): neither the queue lock's holder nor a submitter
    // whose slots wait to be retired can be interrupted by another
    // submission on its own CPU.
    %irq = native.irq_save
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %room:2 = scf.while (%f0 = %c0) : (i64) -> (i64, i1) {
      func.call @qi_retire(%u) : (!llvm.ptr) -> ()
      %free = layout.load %u, @vtd_unit::@iq_free : !llvm.ptr -> i64
      %short = arith.cmpi ult, %free, %need : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi ugt, %now, %dl0 : i64
      %wait = arith.xori %late, %true : i1
      %again = arith.andi %short, %wait : i1
      scf.if %again {
        llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      }
      %has = arith.xori %short, %true : i1
      scf.condition(%again) %f0, %has : i64, i1
    } do {
    ^bb0(%fx: i64, %hx: i1):
      native.pause
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      scf.yield %fx : i64
    }
    %r = scf.if %room#1 -> (i64) {
      %nslots = func.call @qslots(%u) : (!llvm.ptr) -> i64
      %nm = arith.subi %nslots, %c1 : i64
      %dsz = layout.load %u, @vtd_unit::@dsz : !llvm.ptr -> i64
      %tail0 = layout.load %u, @vtd_unit::@iq_tail : !llvm.ptr -> i64
      %first = arith.divui %tail0, %dsz : i64
      %t1 = scf.for %i = %c0 to %n step %c1 iter_args(%t = %tail0) -> (i64) : i64 {
        %k = arith.muli %i, %c2 : i64
        %k1 = arith.addi %k, %c1 : i64
        %lp = llvm.getelementptr %ds[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %hp = llvm.getelementptr %ds[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %lo = llvm.load %lp : !llvm.ptr -> i64
        %hi = llvm.load %hp : !llvm.ptr -> i64
        %s = arith.divui %t, %dsz : i64
        %sp = func.call @qstat(%u, %s) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %inuse, %sp atomic monotonic {alignment = 4 : i64} : i32, !llvm.ptr
        func.call @qi_put(%u, %t, %lo, %hi) : (!llvm.ptr, i64, i64, i64) -> ()
        %ta = arith.addi %t, %dsz : i64
        %tn = arith.andi %ta, %qmask : i64
        scf.yield %tn : i64
      }
      %ws = arith.divui %t1, %dsz : i64
      %wp = func.call @qstat(%u, %ws) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %inuse, %wp atomic monotonic {alignment = 4 : i64} : i32, !llvm.ptr
      %wpi = llvm.ptrtoint %wp : !llvm.ptr to i64
      func.call @qi_put(%u, %t1, %wlo, %wpi) : (!llvm.ptr, i64, i64, i64) -> ()
      %t2a = arith.addi %t1, %dsz : i64
      %t2 = arith.andi %t2a, %qmask : i64
      layout.store %t2, %u, @vtd_unit::@iq_tail : i64, !llvm.ptr
      %free = layout.load %u, @vtd_unit::@iq_free : !llvm.ptr -> i64
      %free1 = arith.subi %free, %need : i64
      layout.store %free1, %u, @vtd_unit::@iq_free : i64, !llvm.ptr
      func.call @vtd_w64(%u, %c136, %t2) : (!llvm.ptr, i64, i64) -> ()
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      // Poll the wait slot without the lock; FSTS only while it is pending.
      %ts0 = llvm.call @monotonic_ns() : () -> i64
      %dl = arith.addi %ts0, %sec : i64
      %res = scf.while (%err = %c0) : (i64) -> i64 {
        %s = llvm.load %wp atomic acquire {alignment = 4 : i64} : !llvm.ptr -> i32
        %fin = arith.cmpi eq, %s, %done32 : i32
        %e2 = scf.if %fin -> (i64) {
          scf.yield %err : i64
        } else {
          %fs = func.call @vtd_r32(%u, %c52) : (!llvm.ptr, i64) -> i64
          %c16 = arith.constant 16 : i64
          %iqeb = arith.andi %fs, %c16 : i64
          %iqe = arith.cmpi ne, %iqeb, %c0 : i64
          %e1 = scf.if %iqe -> (i64) {
            %mine = func.call @qi_fault(%u, %first, %ws) : (!llvm.ptr, i64, i64) -> i1
            %x = arith.select %mine, %eio, %err : i64
            scf.yield %x : i64
          } else {
            scf.yield %err : i64
          }
          %now = llvm.call @monotonic_ns() : () -> i64
          %late = arith.cmpi ugt, %now, %dl : i64
          %x2 = arith.select %late, %etime, %e1 : i64
          scf.yield %x2 : i64
        }
        %timedout = arith.cmpi eq, %e2, %etime : i64
        %stop = arith.ori %fin, %timedout : i1
        %go = arith.xori %stop, %true : i1
        scf.condition(%go) %e2 : i64
      } do {
      ^bb0(%e: i64):
        native.pause
        scf.yield %e : i64
      }
      // Every slot of the submission is done (in queue order); the next
      // submission retires them.
      scf.for %k = %c0 to %need step %c1 : i64 {
        %s0 = arith.addi %first, %k : i64
        %s = arith.andi %s0, %nm : i64
        %sp = func.call @qstat(%u, %s) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %done32, %sp atomic release {alignment = 4 : i64} : i32, !llvm.ptr
      }
      scf.yield %res : i64
    } else {
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      scf.yield %etime : i64
    }
    native.irq_restore %irq
    return %r : i64
  }

  // One descriptor {lo, hi} through qi_n.
  func.func private @qi(%u: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ds = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.getelementptr %ds[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %lo, %ds : i64, !llvm.ptr
    llvm.store %hi, %hp : i64, !llvm.ptr
    %r = func.call @qi_n(%u, %ds, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Two descriptors in one submission (one wait).
  func.func private @qi2(%u: !llvm.ptr, %lo0: i64, %lo1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %ds = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %ds[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %ds[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %ds[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %lo0, %ds : i64, !llvm.ptr
    llvm.store %c0, %p1 : i64, !llvm.ptr
    llvm.store %lo1, %p2 : i64, !llvm.ptr
    llvm.store %c0, %p3 : i64, !llvm.ptr
    %r = func.call @qi_n(%u, %ds, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Read/write drain bits of the unit in QI descriptor positions (DR 7,
  // DW 6) from CAP.DRD (55) / CAP.DWD (54).
  func.func private @drain(%u: !llvm.ptr) -> i64 {
    %c48 = arith.constant 48 : i64
    %c192 = arith.constant 192 : i64
    %cap = layout.load %u, @vtd_unit::@cap : !llvm.ptr -> i64
    %s = arith.shrui %cap, %c48 : i64
    %d = arith.andi %s, %c192 : i64
    return %d : i64
  }

  func.func @vtd_has_qi(%u: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %q = layout.load %u, @vtd_unit::@qi_on : !llvm.ptr -> i64
    %r = arith.cmpi ne, %q, %c0 : i64
    return %r : i1
  }
  func.func @vtd_scalable(%u: !llvm.ptr) -> i1 {
    %c2 = arith.constant 2 : i64
    %m = layout.load %u, @vtd_unit::@mode : !llvm.ptr -> i64
    %r = arith.cmpi eq, %m, %c2 : i64
    return %r : i1
  }

  // Register-based invalidation command: writes `v` to the 64-bit register
  // at `off` (after `iva` to IVA when iva_off >= 0) under the register lock
  // and waits for bit 63 (ICC / IVT) to clear.  0 | -ETIMEDOUT.
  func.func private @reg_inv(%u: !llvm.ptr, %iva_off: i64, %iva: i64, %off: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %busy = arith.constant -9223372036854775808 : i64
    %etime = arith.constant -110 : i64
    %lk = layout.addr %u, @vtd_unit::@reg_lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %hasiva = arith.cmpi sge, %iva_off, %c0 : i64
    scf.if %hasiva {
      func.call @vtd_w64(%u, %iva_off, %iva) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @vtd_w64(%u, %off, %v) : (!llvm.ptr, i64, i64) -> ()
    %ok = func.call @vtd_poll(%u, %off, %true, %busy, %c0) : (!llvm.ptr, i64, i1, i64, i64) -> i1
    func.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %r = arith.select %ok, %c0, %etime : i64
    return %r : i64
  }

  // Write-buffer flush (GCMD.WBF, §6.8) when CAP.RWBF requires one.
  func.func @vtd_wbflush(%u: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %false = arith.constant false
    %cap = layout.load %u, @vtd_unit::@cap : !llvm.ptr -> i64
    %rw = arith.andi %cap, %c16 : i64
    %need = arith.cmpi ne, %rw, %c0 : i64
    %r = scf.if %need -> (i64) {
      %lk = layout.addr %u, @vtd_unit::@reg_lock : !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %wbf = arith.constant 134217728 : i64
      %x = func.call @vtd_gcmd_once(%u, %wbf, %false) : (!llvm.ptr, i64, i1) -> i64
      func.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Context-cache invalidation: global (sid < 0) or device-selective for
  // sid in domain `did`; in scalable mode the PASID cache follows (global
  // or every PASID of the domain).
  func.func @vtd_inv_ctx(%u: !llvm.ptr, %sid: i64, %did: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %m1 = arith.constant -1 : i64
    %glob = arith.cmpi slt, %sid, %c0 : i64
    %ds = arith.shli %did, %c16 : i64
    %qi = func.call @vtd_has_qi(%u) : (!llvm.ptr) -> i1
    %r = scf.if %qi -> (i64) {
      // type 1; G 01 global, 11 device (DID bits 31:16, SID 47:32)
      %gl = arith.constant 17 : i64
      %dv0 = arith.constant 49 : i64
      %ss = arith.shli %sid, %c32 : i64
      %dv1 = arith.ori %dv0, %ds : i64
      %dv = arith.ori %dv1, %ss : i64
      %lo = arith.select %glob, %gl, %dv : i64
      %sm = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
      // Scalable mode: the PASID cache in the same submission (type 7; G
      // 11 global, 00 every PASID of the domain).
      %pg = arith.constant 55 : i64
      %c7 = arith.constant 7 : i64
      %pd = arith.ori %c7, %ds : i64
      %plo = arith.select %glob, %pg, %pd : i64
      %b = scf.if %sm -> (i64) {
        %x = func.call @qi2(%u, %lo, %plo) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @qi(%u, %lo, %c0) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %b : i64
    } else {
      // CCMD: ICC 63, CIRG 62:61 (01 global, 11 device), SID 31:16, DID 15:0
      %icc = arith.constant -9223372036854775808 : i64
      %gg = arith.constant 2305843009213693952 : i64
      %gd = arith.constant 6917529027641081856 : i64
      %ss = arith.shli %sid, %c16 : i64
      %d0 = arith.ori %gd, %ss : i64
      %d1 = arith.ori %d0, %did : i64
      %g = arith.select %glob, %gg, %d1 : i64
      %v = arith.ori %icc, %g : i64
      %c40 = arith.constant 40 : i64
      %x = func.call @reg_inv(%u, %m1, %c0, %c40, %v) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // IOTLB invalidation: global or domain-selective (domain `did`); in
  // scalable mode a PASID-based IOTLB invalidation of PASID 0 follows the
  // domain-selective one (first-stage entries).
  func.func @vtd_inv_tlb(%u: !llvm.ptr, %glob: i1, %did: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c42 = arith.constant 42 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %dr = func.call @drain(%u) : (!llvm.ptr) -> i64
    %ds = arith.shli %did, %c16 : i64
    %qi = func.call @vtd_has_qi(%u) : (!llvm.ptr) -> i1
    %r = scf.if %qi -> (i64) {
      // type 2; G 01 global, 10 domain (DID bits 31:16)
      %gl = arith.constant 18 : i64
      %c34 = arith.constant 34 : i64
      %dsel = arith.ori %c34, %ds : i64
      %g = arith.select %glob, %gl, %dsel : i64
      %lo = arith.ori %g, %dr : i64
      %sm = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
      %nglob = arith.xori %glob, %true : i1
      %more = arith.andi %sm, %nglob : i1
      %b = scf.if %more -> (i64) {
        // In the same submission: type 6, G 10 (all mappings of the
        // PASID), the domain, PASID 0.
        %c38 = arith.constant 38 : i64
        %plo = arith.ori %c38, %ds : i64
        %x = func.call @qi2(%u, %lo, %plo) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @qi(%u, %lo, %c0) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %b : i64
    } else {
      // IOTLB register (ECAP.IRO * 16 + 8): IVT 63, IIRG 61:60 (01 global,
      // 10 domain), DR 49, DW 48, DID 47:32
      %ivt = arith.constant -9223372036854775808 : i64
      %gg = arith.constant 1152921504606846976 : i64
      %gd0 = arith.constant 2305843009213693952 : i64
      %dd = arith.shli %did, %c32 : i64
      %gd = arith.ori %gd0, %dd : i64
      %g = arith.select %glob, %gg, %gd : i64
      %drr = arith.shli %dr, %c42 : i64
      %v0 = arith.ori %ivt, %g : i64
      %v = arith.ori %v0, %drr : i64
      %iro = layout.load %u, @vtd_unit::@iotlb_off : !llvm.ptr -> i64
      %off = arith.addi %iro, %c8 : i64
      %x = func.call @reg_inv(%u, %m1, %c0, %off, %v) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Page-selective-within-domain invalidation of the 2^am pages at addr
  // (aligned to that size): IOTLB type 2 with G 11 (legacy), PASID-based
  // IOTLB type 6 with G 11 for PASID 0 (scalable), or the IVA and IOTLB
  // registers with IIRG 11.  IH 0: paging-structure caches are invalidated
  // as well.
  func.func @vtd_inv_psi(%u: !llvm.ptr, %did: i64, %addr: i64, %am: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c42 = arith.constant 42 : i64
    %dr = func.call @drain(%u) : (!llvm.ptr) -> i64
    %ds = arith.shli %did, %c16 : i64
    %hi = arith.ori %addr, %am : i64
    %qi = func.call @vtd_has_qi(%u) : (!llvm.ptr) -> i1
    %r = scf.if %qi -> (i64) {
      %sm = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
      %c50 = arith.constant 50 : i64
      %c54 = arith.constant 54 : i64
      %l0 = arith.ori %c50, %dr : i64
      %legacy = arith.ori %l0, %ds : i64
      %pasid = arith.ori %c54, %ds : i64
      %lo = arith.select %sm, %pasid, %legacy : i64
      %x = func.call @qi(%u, %lo, %hi) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %ivt = arith.constant -9223372036854775808 : i64
      %gp = arith.constant 3458764513820540928 : i64
      %dd = arith.shli %did, %c32 : i64
      %drr = arith.shli %dr, %c42 : i64
      %v0 = arith.ori %ivt, %gp : i64
      %v1 = arith.ori %v0, %dd : i64
      %v = arith.ori %v1, %drr : i64
      %iro = layout.load %u, @vtd_unit::@iotlb_off : !llvm.ptr -> i64
      %off = arith.addi %iro, %c8 : i64
      %x = func.call @reg_inv(%u, %iro, %hi, %off, %v) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Interrupt entry cache invalidation (type 4): global (index < 0) or of
  // one IRTE (G = 1, IIDX bits 47:32).
  func.func @vtd_inv_iec(%u: !llvm.ptr, %index: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %glob = arith.cmpi slt, %index, %c0 : i64
    %ix = arith.shli %index, %c32 : i64
    %sel = arith.ori %ix, %c20 : i64
    %lo = arith.select %glob, %c4, %sel : i64
    %r = func.call @qi(%u, %lo, %c0) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // Domain-wide IOTLB invalidation of domain d after the write-buffer
  // flush, coalesced by flush generation (header): returns once an
  // invalidation that started after the call has completed.  0 | errno of
  // the invalidation this caller issued.
  func.func @vtd_inv_domain(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %u = layout.load %d, @vtd_domain::@unit : !llvm.ptr -> !llvm.ptr
    %did = layout.load %d, @vtd_domain::@did : !llvm.ptr -> i64
    %sp = layout.addr %d, @vtd_domain::@fl_start : !llvm.ptr
    %dp = layout.addr %d, @vtd_domain::@fl_done : !llvm.ptr
    %bp = layout.addr %d, @vtd_domain::@fl_busy : !llvm.ptr
    %s0 = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %need = arith.addi %s0, %c1 : i64
    // (result, -1 while pending; whether this caller issued it)
    %w:2 = scf.while (%res = %m1, %mine = %false) : (i64, i1) -> (i64, i1) {
      %pend = arith.cmpi eq, %res, %m1 : i64
      scf.condition(%pend) %res, %mine : i64, i1
    } do {
    ^bb0(%x: i64, %m: i1):
      %dn = llvm.load %dp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %covered = arith.cmpi uge, %dn, %need : i64
      %y:2 = scf.if %covered -> (i64, i1) {
        scf.yield %c0, %m : i64, i1
      } else {
        %cx = llvm.cmpxchg %bp, %c0, %c1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %cx[1] : !llvm.struct<(i64, i1)>
        %z:2 = scf.if %won -> (i64, i1) {
          // Generation s >= need: it starts after this caller arrived.
          // Interrupts off while fl_busy is held: a flush from interrupt
          // context on this CPU would wait for it forever.
          %irq = native.irq_save
          %st = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          %s = arith.addi %st, %c1 : i64
          llvm.store %s, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          %wb = func.call @vtd_wbflush(%u) : (!llvm.ptr) -> i64
          %wok = arith.cmpi eq, %wb, %c0 : i64
          %t = scf.if %wok -> (i64) {
            %v = func.call @vtd_inv_tlb(%u, %false, %did) : (!llvm.ptr, i1, i64) -> i64
            scf.yield %v : i64
          } else {
            scf.yield %wb : i64
          }
          %ok = arith.cmpi eq, %t, %c0 : i64
          scf.if %ok {
            llvm.store %s, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          }
          llvm.store %c0, %bp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          native.irq_restore %irq
          %fp = layout.addr %u, @vtd_unit::@dflush : !llvm.ptr
          %o = llvm.atomicrmw add %fp, %c1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
          scf.yield %t, %true : i64, i1
        } else {
          native.pause
          scf.yield %m1, %m : i64, i1
        }
        scf.yield %z#0, %z#1 : i64, i1
      }
      scf.yield %y#0, %y#1 : i64, i1
    }
    %joined = arith.xori %w#1, %true : i1
    scf.if %joined {
      %jp = layout.addr %u, @vtd_unit::@dflush_joined : !llvm.ptr
      %o = llvm.atomicrmw add %jp, %c1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    }
    return %w#0 : i64
  }
}
