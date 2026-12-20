// Count-Min sketch with conservative update: approximate frequencies of a
// stream of keys in fixed memory (G. Cormode, S. Muthukrishnan, "An
// Improved Data Stream Summary: The Count-Min Sketch and its
// Applications", J. Algorithms 55(1), 2005; conservative update from
// C. Estan, G. Varghese, "New Directions in Traffic Measurement and
// Accounting", SIGCOMM 2002).
//
// d rows of w counters.  For accuracy eps and failure probability delta,
// w = e / eps (rounded up to a power of two) and d = ceil(ln(1 / delta)).
// A key is a 64-bit value from cms_hash (SipHash-2-4 keyed with the
// sketch's secret, lib/hash/siphash.mlir, so a stream chosen by an
// adversary who does not know the key cannot aim at collisions); row i
// uses counter mix64(h ^ i * 0x9E3779B97F4A7C15) mod w (lib/hash/mix.mlir,
// a bijection: distinct keys collide in a row with probability 1/w,
// independently across rows up to 64-bit hash collisions).
//
// Update (conservative): the estimate is the minimum of the key's d
// counters; adding c raises each of them only to estimate + c (never
// beyond), which keeps every counter an upper bound of the true count of
// every key mapped to it but adds less collision mass than incrementing all
// d.  Guarantees for a stream of total weight N: estimate >= true count
// always; estimate <= true count + eps N with probability >= 1 - delta
// (paper, Theorem 1; conservative update only lowers estimates).
//
// Per-CPU sketches (the sketch is linear: Cormode & Muthukrishnan 2005,
// section 4, "the sum of sketches is the sketch of the union").  Every
// CPU updates its own block of d x w counters: cms_add runs the
// conservative update against the current CPU's block with interrupts
// disabled (so one updater per block at a time; each write is an atomic
// unsigned max, since other CPUs read the block), and the estimate is the
// minimum over rows of the counters summed over every CPU's block.  Each
// per-CPU counter bounds the count of every key mapped to it in that CPU's
// substream, so the sums bound the whole stream's counts: estimate >= true
// count always, and the eps N bound per CPU substream N_c sums to eps N.
// A CPU's block is allocated on its first add (CPU 0's with the sketch)
// and published with a CAS; if that allocation fails the add counts
// plainly (an atomic add of c to all d counters, the non-conservative
// update, safe concurrently with the owner's max) into CPU 0's block.
//
// API:
//   cms_new(eps_ppm, delta_ppm, k0, k1) -> s | null   eps = eps_ppm / 10^6
//       (1 .. 10^6), delta = delta_ppm / 10^6 (1 .. 999999), SipHash key
//       (k0, k1); null on bad arguments or out of memory
//   cms_free(s)                   not concurrent with the others
//   cms_hash(s, p, n) -> key      SipHash-2-4 of bytes [p, p + n)
//   cms_add(s, key, c) -> estimate of key after adding weight c
//   cms_estimate(s, key) -> estimate
// (N, the stream weight, is @cms::@total.)  cms_add and cms_estimate may run
// concurrently from any CPU and any context without a lock.  Complexity:
// add O(d (P + 1)) and estimate O(d P) for the P CPUs that have added;
// space 8 d w bytes per CPU that added plus a 552-byte header (layout
// @cms, guest/layout/sketch.mlir).
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @mix64(i64) -> i64
  llvm.func @siphash(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @cpu_id() -> i64

  func.func @cms_new(%eps: i64, %delta: i64, %k0: i64, %k1: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %million = arith.constant 1000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %e1 = arith.cmpi uge, %eps, %c1 : i64
    %e2 = arith.cmpi ule, %eps, %million : i64
    %d1 = arith.cmpi uge, %delta, %c1 : i64
    %d2 = arith.cmpi ult, %delta, %million : i64
    %ea = arith.andi %e1, %e2 : i1
    %da = arith.andi %d1, %d2 : i1
    %ok = arith.andi %ea, %da : i1
    %r = scf.if %ok -> (!llvm.ptr) {
      // w: the power of two >= e * 10^6 / eps_ppm.
      %ef = arith.constant 2718281.828459045 : f64
      %epsf = arith.uitofp %eps : i64 to f64
      %wf = arith.divf %ef, %epsf : f64
      %w = scf.while (%x = %c1) : (i64) -> i64 {
        %xf = arith.uitofp %x : i64 to f64
        %small = arith.cmpf olt, %xf, %wf : f64
        scf.condition(%small) %x : i64
      } do {
      ^bb0(%bx: i64):
        %nx = arith.muli %bx, %c2 : i64
        scf.yield %nx : i64
      }
      // d: the least d with e^-d <= delta.
      %invE = arith.constant 0.36787944117144233 : f64
      %one = arith.constant 1.0 : f64
      %mf = arith.constant 1.0e6 : f64
      %delf = arith.uitofp %delta : i64 to f64
      %target = arith.divf %delf, %mf : f64
      %dd:2 = scf.while (%d = %c0, %p = %one) : (i64, f64) -> (i64, f64) {
        %above = arith.cmpf ogt, %p, %target : f64
        scf.condition(%above) %d, %p : i64, f64
      } do {
      ^bb0(%bd: i64, %bp: f64):
        %nd = arith.addi %bd, %c1 : i64
        %np = arith.mulf %bp, %invE : f64
        scf.yield %nd, %np : i64, f64
      }
      %cells = arith.muli %w, %dd#0 : i64
      %cb = arith.muli %cells, %c8 : i64
      %hsz = layout.size @cms
      %s = llvm.call @alloc_zeroed(%hsz) : (i64) -> !llvm.ptr
      %b0 = llvm.call @alloc_zeroed(%cb) : (i64) -> !llvm.ptr
      %g1 = llvm.icmp "ne" %s, %null : !llvm.ptr
      %g2 = llvm.icmp "ne" %b0, %null : !llvm.ptr
      %got = arith.andi %g1, %g2 : i1
      %res = scf.if %got -> (!llvm.ptr) {
        layout.store %w, %s, @cms::@width : i64, !llvm.ptr
        layout.store %dd#0, %s, @cms::@depth : i64, !llvm.ptr
        layout.store %k0, %s, @cms::@k0 : i64, !llvm.ptr
        layout.store %k1, %s, @cms::@k1 : i64, !llvm.ptr
        layout.store %b0, %s, @cms::@cells[%c0] : !llvm.ptr, !llvm.ptr
        scf.yield %s : !llvm.ptr
      } else {
        llvm.call @free(%s) : (!llvm.ptr) -> ()
        llvm.call @free(%b0) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %res : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @cms_free(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %s, %null : !llvm.ptr
    scf.if %has {
      %ncpu = layout.constant @MAX_CPUS
      scf.for %cpu = %c0 to %ncpu step %c1 : i64 {
        %b = layout.load %s, @cms::@cells[%cpu] : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%b) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%s) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @cms_hash(%s: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %k0 = layout.load %s, @cms::@k0 : !llvm.ptr -> i64
    %k1 = layout.load %s, @cms::@k1 : !llvm.ptr -> i64
    %h = llvm.call @siphash(%p, %n, %k0, %k1, %c2, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    return %h : i64
  }

  // Column of key in row i (row-major offset into a block).
  func.func private @cms_idx(%s: !llvm.ptr, %key: i64, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %golden = arith.constant -7046029254386353131 : i64
    %w = layout.load %s, @cms::@width : !llvm.ptr -> i64
    %salt = arith.muli %i, %golden : i64
    %x = arith.xori %key, %salt : i64
    %h = llvm.call @mix64(%x) : (i64) -> i64
    %mask = arith.subi %w, %c1 : i64
    %col = arith.andi %h, %mask : i64
    %row = arith.muli %i, %w : i64
    %idx = arith.addi %row, %col : i64
    return %idx : i64
  }

  // CPU cpu's block, or null before its first add.
  func.func private @cms_block(%s: !llvm.ptr, %cpu: i64) -> !llvm.ptr {
    %bp = layout.addr %s, @cms::@cells[%cpu] : !llvm.ptr
    %b = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %b : !llvm.ptr
  }

  // Allocates CPU cpu's block if it has none (CAS; the loser frees its own).
  func.func private @cms_ensure(%s: !llvm.ptr, %cpu: i64) {
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cur = func.call @cms_block(%s, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %cur, %null : !llvm.ptr
    scf.if %none {
      %w = layout.load %s, @cms::@width : !llvm.ptr -> i64
      %d = layout.load %s, @cms::@depth : !llvm.ptr -> i64
      %cells = arith.muli %w, %d : i64
      %cb = arith.muli %cells, %c8 : i64
      %b = llvm.call @alloc_zeroed(%cb) : (i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %b, %null : !llvm.ptr
      scf.if %got {
        %bp = layout.addr %s, @cms::@cells[%cpu] : !llvm.ptr
        %x = llvm.cmpxchg %bp, %null, %b acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %won = llvm.extractvalue %x[1] : !llvm.struct<(ptr, i1)>
        scf.if %won {
        } else {
          llvm.call @free(%b) : (!llvm.ptr) -> ()
        }
      }
    }
    return
  }

  func.func @cms_estimate(%s: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %imax = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = layout.load %s, @cms::@depth : !llvm.ptr -> i64
    %ncpu = layout.constant @MAX_CPUS
    %m = scf.for %i = %c0 to %d step %c1 iter_args(%acc = %imax) -> (i64) : i64 {
      %idx = func.call @cms_idx(%s, %key, %i) : (!llvm.ptr, i64, i64) -> i64
      %sum = scf.for %cpu = %c0 to %ncpu step %c1 iter_args(%t = %c0) -> (i64) : i64 {
        %b = func.call @cms_block(%s, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
        %has = llvm.icmp "ne" %b, %null : !llvm.ptr
        %v = scf.if %has -> (i64) {
          %p = llvm.getelementptr %b[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %x = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %t1 = arith.addi %t, %v : i64
        scf.yield %t1 : i64
      }
      %a = arith.minui %acc, %sum : i64
      scf.yield %a : i64
    }
    return %m : i64
  }

  func.func @cms_add(%s: !llvm.ptr, %key: i64, %c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %imax = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = layout.load %s, @cms::@depth : !llvm.ptr -> i64
    %cpu0 = llvm.call @cpu_id() : () -> i64
    func.call @cms_ensure(%s, %cpu0) : (!llvm.ptr, i64) -> ()
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %b = func.call @cms_block(%s, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %b, %null : !llvm.ptr
    scf.if %has {
      // Conservative update on this CPU's block (its only writer now).
      %est = scf.for %i = %c0 to %d step %c1 iter_args(%acc = %imax) -> (i64) : i64 {
        %idx = func.call @cms_idx(%s, %key, %i) : (!llvm.ptr, i64, i64) -> i64
        %p = llvm.getelementptr %b[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %a = arith.minui %acc, %v : i64
        scf.yield %a : i64
      }
      %want = arith.addi %est, %c : i64
      scf.for %i = %c0 to %d step %c1 : i64 {
        %idx = func.call @cms_idx(%s, %key, %i) : (!llvm.ptr, i64, i64) -> i64
        %p = llvm.getelementptr %b[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o = llvm.atomicrmw umax %p, %want monotonic : !llvm.ptr, i64
      }
    } else {
      // No block for this CPU (allocation failed): plain update of CPU 0's.
      %b0 = func.call @cms_block(%s, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.for %i = %c0 to %d step %c1 : i64 {
        %idx = func.call @cms_idx(%s, %key, %i) : (!llvm.ptr, i64, i64) -> i64
        %p = llvm.getelementptr %b0[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o = llvm.atomicrmw add %p, %c monotonic : !llvm.ptr, i64
      }
    }
    native.irq_restore %fl
    %tp = layout.addr %s, @cms::@total : !llvm.ptr
    %t = llvm.atomicrmw add %tp, %c monotonic : !llvm.ptr, i64
    %r = func.call @cms_estimate(%s, %key) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }
}
