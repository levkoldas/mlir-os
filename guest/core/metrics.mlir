// System metrics time series (shell `stats --history`).
//
// A batch-class sampler continuation (work.start: no stack of its own;
// between runs its frame waits on the exact timer heap) wakes on an
// absolute 1 s grid (t0 + k s, a work.periodic loop expanded by
// ring0-expand-work into a deadline await) and records one row: monotonic
// time (ns), scheduler switches, interrupts taken, NIC bytes received and
// sent (cumulative counters, net_stat 12 and 13), free memory in 0.01 %
// units and the CPU busy permille of the second just ended (all CPUs'
// busy time over their busy plus idle time since the previous row,
// sched_cpu_stat 9 and 8: task-clock time, so interrupt and steal time
// count in neither; the first row averages since boot).  Rows fill a raw
// block of METRICS_BLOCK (64); a full block is compressed into a ring of
// METRICS_RING (16) encoded blocks, the oldest overwritten, so about 17
// minutes are kept.  Per column:
//   time        delta-of-delta (Gorilla, lib/compress/dod.mlir): the regular
//               grid costs one bit per row
//   switches    i64 base + i32 deltas, decoded by prefix sum
//               (lib/compress/delta.mlir; < 2^31 switches per second)
//   interrupts  per-row increases run-length encoded; read back and
//               aggregated on the runs (lib/compress/runagg.mlir)
//   rx, tx      row 0 then deltas as zigzag LEB128 varints
//               (lib/compress/varint.mlir), cumulated by prefix sum
//               (lib/algo/scan.mlir)
//   busy        the same: a busy permille moves little from one second to
//               the next, so most rows take one byte (at most two:
//               |delta| <= 1000)
//   free %      decimal ALP (lib/compress/alp.mlir) with factor 100 (whole
//               percents become small integers, the rest exceptions), then
//               zigzag varints
// The sampler's wake-up lateness goes into a Fenwick tree over log2 buckets
// of microseconds (lib/container/fenwick.mlir) for quantiles.
//
// Per-CPU busy time is not a history column: the CPU count varies with the
// machine and each CPU's current split is one sched_cpu_stat away.
//
// Beyond the ring, every sample's per-second rates of the four counters
// (switches, interrupts, rx and tx bytes: the increase since the previous
// sample scaled to 1 s) go into one KLL sketch per column since boot
// (lib/sketch/kll.mlir; Karnin, Lang, Liberty, FOCS 2016): bounded memory
// (10 KiB per column whatever the uptime) and quantiles within 1.3% of
// rank, so `stats --history` reports p50, p99 and the exact maximum over
// the whole uptime, not only the last 17 minutes.
//
// API:
//   metrics_start() -> 0 | -EBUSY | -ENOMEM     starts the sampler (kmain)
//   metrics_history(out, max) -> n | -ENODEV
//       the newest n <= max rows, oldest first, column-major in out
//       (METRICS_COLS = 7 * max i64): out[c * max + i] for c = time,
//       switches, interrupts, rx bytes, tx bytes, free %, CPU busy
//       permille
//   metrics_late_quantile(permille) -> us | -1 (no samples)
//       upper bound (2^b us) of the bucket holding that lateness quantile
//   metrics_late_over(us) -> samples whose lateness bucket lies above us
//   metrics_rate_summary(col, out) -> n | -ENODEV | -EINVAL
//       col 0..3 = switches, interrupts, rx bytes, tx bytes per second: n
//       rates since boot; when n > 0, out[0] = p50, out[1] = p99, out[2]
//       = maximum (exact)
// Complexity: a sample O(CPUs) for the busy column plus O(1) amortised
// (O(METRICS_BLOCK) when a block is encoded, plus the KLL insertions);
// metrics_history O(rows kept * runs per block); lateness quantiles
// O(log^2 32); a rate summary O(64 * levels * log k + k log k) with the
// lock held.
// State and ring are allocated once (layout @metrics, @metrics_block); one
// spinlock (irqsave) orders the sampler against readers.
module {
  llvm.mlir.global internal @state() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }

  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @sched_switch_count() -> i64
  llvm.func @isr_entry_count_get() -> i64
  llvm.func @net_stat(i64) -> i64
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @phys_free_pages() -> i64
  llvm.func @phys_total_pages() -> i64
  llvm.func @dod_encode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @dod_decode(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @delta_scan(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @alp_encode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alp_decode(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vi_senc(i64, !llvm.ptr) -> i64
  llvm.func @vi_sdec(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @run_pick(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @scan_inclusive_i64(!llvm.ptr, i64) -> i64
  llvm.func @scan_exclusive_i64(!llvm.ptr, i64) -> i64
  llvm.func @bit_add(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bit_prefix(!llvm.ptr, i64, i64) -> i64
  llvm.func @bit_range(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @kll_init(!llvm.ptr, i64)
  llvm.func @kll_add(!llvm.ptr, i64)
  llvm.func @kll_count(!llvm.ptr) -> i64
  llvm.func @kll_quantile(!llvm.ptr, i64) -> i64

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  //===-- encoding ------------------------------------------------------------===//

  // Zigzag varints of v[0], v[i] - v[i-1] (diff) or v[i] (no diff) into buf;
  // returns the byte length (<= 10 per row).
  func.func private @put_varints(%v: !llvm.ptr, %n: i64, %diff: i1, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %len = scf.for %i = %c0 to %n step %c1 iter_args(%at = %c0) -> (i64) : i64 {
      %x = func.call @ld(%v, %i) : (!llvm.ptr, i64) -> i64
      %first = arith.cmpi eq, %i, %c0 : i64
      %im1 = arith.subi %i, %c1 : i64
      %prev_i = arith.select %first, %c0, %im1 : i64
      %prev0 = func.call @ld(%v, %prev_i) : (!llvm.ptr, i64) -> i64
      %usediff = arith.andi %diff, %first : i1
      %t = arith.constant true
      %notfirst = arith.xori %first, %t : i1
      %d = arith.andi %diff, %notfirst : i1
      %prev = arith.select %d, %prev0, %c0 : i64
      %delta = arith.subi %x, %prev : i64
      %p = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = llvm.call @vi_senc(%delta, %p) : (i64, !llvm.ptr) -> i64
      %at2 = arith.addi %at, %w : i64
      scf.yield %at2 : i64
    }
    return %len : i64
  }

  // Inverse of put_varints: n rows into out (cumulated when diff).
  func.func private @get_varints(%buf: !llvm.ptr, %len: i64, %n: i64, %diff: i1, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %used = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %end = scf.for %i = %c0 to %n step %c1 iter_args(%at = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %left = arith.subi %len, %at : i64
      %v = llvm.call @vi_sdec(%p, %left, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %u = llvm.load %used : !llvm.ptr -> i64
      func.call @st(%out, %i, %v) : (!llvm.ptr, i64, i64) -> ()
      %at2 = arith.addi %at, %u : i64
      scf.yield %at2 : i64
    }
    scf.if %diff {
      %s = llvm.call @scan_inclusive_i64(%out, %n) : (!llvm.ptr, i64) -> i64
    }
    return
  }

  // Compresses the full raw block of state m into block b.
  func.func private @encode_block(%m: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %t = arith.constant true
    %f = arith.constant false
    %n = layout.constant @METRICS_BLOCK
    %nm1 = arith.subi %n, %c1 : i64
    %ts = layout.addr %m, @metrics::@t : !llvm.ptr
    %tb = layout.addr %b, @metrics_block::@t_buf : !llvm.ptr
    %bits = llvm.call @dod_encode(%ts, %n, %tb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    layout.store %bits, %b, @metrics_block::@t_bits : i64, !llvm.ptr
    // Switches: base then i32 deltas, little-endian (x86 stores).
    %sw = layout.addr %m, @metrics::@sw : !llvm.ptr
    %ss = layout.addr %b, @metrics_block::@sw_stream : !llvm.ptr
    %sw0 = func.call @ld(%sw, %c0) : (!llvm.ptr, i64) -> i64
    llvm.store %sw0, %ss {alignment = 1 : i64} : i64, !llvm.ptr
    scf.for %i = %c1 to %n step %c1 : i64 {
      %im1 = arith.subi %i, %c1 : i64
      %a = func.call @ld(%sw, %im1) : (!llvm.ptr, i64) -> i64
      %v = func.call @ld(%sw, %i) : (!llvm.ptr, i64) -> i64
      %d = arith.subi %v, %a : i64
      %d32 = arith.trunci %d : i64 to i32
      %o0 = arith.muli %im1, %c4 : i64
      %o = arith.addi %o0, %c8 : i64
      %p = llvm.getelementptr %ss[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %d32, %p {alignment = 1 : i64} : i32, !llvm.ptr
    }
    // Interrupts: runs of equal per-row increases (row 0 increase 0).
    %irq = layout.addr %m, @metrics::@irq : !llvm.ptr
    %vals = layout.addr %b, @metrics_block::@irq_vals : !llvm.ptr
    %cnts = layout.addr %b, @metrics_block::@irq_counts : !llvm.ptr
    %irq0 = func.call @ld(%irq, %c0) : (!llvm.ptr, i64) -> i64
    layout.store %irq0, %b, @metrics_block::@irq_base : i64, !llvm.ptr
    func.call @st(%vals, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%cnts, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
    %runs = scf.for %i = %c1 to %n step %c1 iter_args(%r = %c1) -> (i64) : i64 {
      %im1 = arith.subi %i, %c1 : i64
      %a = func.call @ld(%irq, %im1) : (!llvm.ptr, i64) -> i64
      %v = func.call @ld(%irq, %i) : (!llvm.ptr, i64) -> i64
      %d = arith.subi %v, %a : i64
      %last = arith.subi %r, %c1 : i64
      %lv = func.call @ld(%vals, %last) : (!llvm.ptr, i64) -> i64
      %same = arith.cmpi eq, %lv, %d : i64
      %r2 = scf.if %same -> (i64) {
        %lc = func.call @ld(%cnts, %last) : (!llvm.ptr, i64) -> i64
        %lc1 = arith.addi %lc, %c1 : i64
        func.call @st(%cnts, %last, %lc1) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %r : i64
      } else {
        func.call @st(%vals, %r, %d) : (!llvm.ptr, i64, i64) -> ()
        func.call @st(%cnts, %r, %c1) : (!llvm.ptr, i64, i64) -> ()
        %r1 = arith.addi %r, %c1 : i64
        scf.yield %r1 : i64
      }
      scf.yield %r2 : i64
    }
    layout.store %runs, %b, @metrics_block::@irq_nruns : i64, !llvm.ptr
    %rx = layout.addr %m, @metrics::@rx : !llvm.ptr
    %rxb = layout.addr %b, @metrics_block::@rx_buf : !llvm.ptr
    %rxl = func.call @put_varints(%rx, %n, %t, %rxb) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
    layout.store %rxl, %b, @metrics_block::@rx_len : i64, !llvm.ptr
    %tx = layout.addr %m, @metrics::@tx : !llvm.ptr
    %txb = layout.addr %b, @metrics_block::@tx_buf : !llvm.ptr
    %txl = func.call @put_varints(%tx, %n, %t, %txb) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
    layout.store %txl, %b, @metrics_block::@tx_len : i64, !llvm.ptr
    // Free memory: ALP with factor 100, then varints of its output.
    %mem = layout.addr %m, @metrics::@mem : !llvm.ptr
    %bm = layout.addr %b, @metrics_block::@mem_bitmap : !llvm.ptr
    %enc = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    %exc = llvm.call @alp_encode(%mem, %n, %c100, %enc, %bm) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %mb = layout.addr %b, @metrics_block::@mem_buf : !llvm.ptr
    %ml = func.call @put_varints(%enc, %n, %f, %mb) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
    layout.store %ml, %b, @metrics_block::@mem_len : i64, !llvm.ptr
    %cpu = layout.addr %m, @metrics::@cpu : !llvm.ptr
    %cb = layout.addr %b, @metrics_block::@cpu_buf : !llvm.ptr
    %cl = func.call @put_varints(%cpu, %n, %t, %cb) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
    layout.store %cl, %b, @metrics_block::@cpu_len : i64, !llvm.ptr
    return
  }

  // Decodes block b into the METRICS_COLS columns at out (column stride `stride`,
  // rows from `row`).
  func.func private @decode_block(%b: !llvm.ptr, %out: !llvm.ptr, %stride: i64, %row: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %t = arith.constant true
    %f = arith.constant false
    %n = layout.constant @METRICS_BLOCK
    %nm1 = arith.subi %n, %c1 : i64
    %col0 = llvm.getelementptr %out[%row] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %col1 = llvm.getelementptr %col0[%stride] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %col2 = llvm.getelementptr %col1[%stride] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %col3 = llvm.getelementptr %col2[%stride] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %col4 = llvm.getelementptr %col3[%stride] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %col5 = llvm.getelementptr %col4[%stride] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %col6 = llvm.getelementptr %col5[%stride] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %tb = layout.addr %b, @metrics_block::@t_buf : !llvm.ptr
    %bits = layout.load %b, @metrics_block::@t_bits : !llvm.ptr -> i64
    %e0 = llvm.call @dod_decode(%tb, %bits, %n, %col0) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ss = layout.addr %b, @metrics_block::@sw_stream : !llvm.ptr
    %s = llvm.call @delta_scan(%ss, %nm1, %col1) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    // Interrupts: row increases picked from the runs, cumulated from the
    // base.
    %vals = layout.addr %b, @metrics_block::@irq_vals : !llvm.ptr
    %cnts = layout.addr %b, @metrics_block::@irq_counts : !llvm.ptr
    %nr = layout.load %b, @metrics_block::@irq_nruns : !llvm.ptr -> i64
    %base = layout.load %b, @metrics_block::@irq_base : !llvm.ptr -> i64
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %e = llvm.call @run_pick(%vals, %cnts, %nr, %i, %slot) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %d = llvm.load %slot : !llvm.ptr -> i64
      %first = arith.cmpi eq, %i, %c0 : i64
      %v = arith.select %first, %base, %d : i64
      func.call @st(%col2, %i, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    %x = llvm.call @scan_inclusive_i64(%col2, %n) : (!llvm.ptr, i64) -> i64
    %rxb = layout.addr %b, @metrics_block::@rx_buf : !llvm.ptr
    %rxl = layout.load %b, @metrics_block::@rx_len : !llvm.ptr -> i64
    func.call @get_varints(%rxb, %rxl, %n, %t, %col3) : (!llvm.ptr, i64, i64, i1, !llvm.ptr) -> ()
    %txb = layout.addr %b, @metrics_block::@tx_buf : !llvm.ptr
    %txl = layout.load %b, @metrics_block::@tx_len : !llvm.ptr -> i64
    func.call @get_varints(%txb, %txl, %n, %t, %col4) : (!llvm.ptr, i64, i64, i1, !llvm.ptr) -> ()
    %enc = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    %mb = layout.addr %b, @metrics_block::@mem_buf : !llvm.ptr
    %ml = layout.load %b, @metrics_block::@mem_len : !llvm.ptr -> i64
    func.call @get_varints(%mb, %ml, %n, %f, %enc) : (!llvm.ptr, i64, i64, i1, !llvm.ptr) -> ()
    %bm = layout.addr %b, @metrics_block::@mem_bitmap : !llvm.ptr
    %e5 = llvm.call @alp_decode(%enc, %bm, %n, %c100, %col5) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %cb = layout.addr %b, @metrics_block::@cpu_buf : !llvm.ptr
    %cl = layout.load %b, @metrics_block::@cpu_len : !llvm.ptr -> i64
    func.call @get_varints(%cb, %cl, %n, %t, %col6) : (!llvm.ptr, i64, i64, i1, !llvm.ptr) -> ()
    return
  }

  //===-- sampling ------------------------------------------------------------===//

  // CPU busy permille since the previous sample (the sampler's own
  // state; the first sample: since boot).
  func.func private @busy_permille(%m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c1000 = arith.constant 1000 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %sums:2 = scf.for %c = %c0 to %n step %c1 iter_args(%bs = %c0, %is = %c0) -> (i64, i64) : i64 {
      %i = llvm.call @sched_cpu_stat(%c, %c8) : (i64, i64) -> i64
      %b = llvm.call @sched_cpu_stat(%c, %c9) : (i64, i64) -> i64
      %bs1 = arith.addi %bs, %b : i64
      %is1 = arith.addi %is, %i : i64
      scf.yield %bs1, %is1 : i64, i64
    }
    %pb = layout.load %m, @metrics::@prev_busy : !llvm.ptr -> i64
    %pi = layout.load %m, @metrics::@prev_idle : !llvm.ptr -> i64
    layout.store %sums#0, %m, @metrics::@prev_busy : i64, !llvm.ptr
    layout.store %sums#1, %m, @metrics::@prev_idle : i64, !llvm.ptr
    %db0 = arith.subi %sums#0, %pb : i64
    %di0 = arith.subi %sums#1, %pi : i64
    %db = arith.maxsi %db0, %c0 : i64
    %di = arith.maxsi %di0, %c0 : i64
    %tot = arith.addi %db, %di : i64
    %t1 = arith.maxsi %tot, %c1 : i64
    // db * 1000 overflows only past 9.2e15 busy ns (107 CPU-days) between
    // two samples.
    %bk = arith.muli %db, %c1000 : i64
    %p = arith.divui %bk, %t1 : i64
    return %p : i64
  }

  func.func private @sample(%m: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c10000 = arith.constant 10000 : i64
    %sw = llvm.call @sched_switch_count() : () -> i64
    %irq = llvm.call @isr_entry_count_get() : () -> i64
    %rx = llvm.call @net_stat(%c12) : (i64) -> i64
    %tx = llvm.call @net_stat(%c13) : (i64) -> i64
    %busy = func.call @busy_permille(%m) : (!llvm.ptr) -> i64
    %free = llvm.call @phys_free_pages() : () -> i64
    %total = llvm.call @phys_total_pages() : () -> i64
    %tot1 = arith.maxui %total, %c1 : i64
    %fs = arith.muli %free, %c10000 : i64
    %pct = arith.divui %fs, %tot1 : i64
    %lk = layout.addr %m, @metrics::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %i = layout.load %m, @metrics::@cur_n : !llvm.ptr -> i64
    %pt = layout.addr %m, @metrics::@t[%i] : !llvm.ptr
    llvm.store %now, %pt : i64, !llvm.ptr
    %psw = layout.addr %m, @metrics::@sw[%i] : !llvm.ptr
    llvm.store %sw, %psw : i64, !llvm.ptr
    %pirq = layout.addr %m, @metrics::@irq[%i] : !llvm.ptr
    llvm.store %irq, %pirq : i64, !llvm.ptr
    %prx = layout.addr %m, @metrics::@rx[%i] : !llvm.ptr
    llvm.store %rx, %prx : i64, !llvm.ptr
    %ptx = layout.addr %m, @metrics::@tx[%i] : !llvm.ptr
    llvm.store %tx, %ptx : i64, !llvm.ptr
    %pmem = layout.addr %m, @metrics::@mem[%i] : !llvm.ptr
    llvm.store %pct, %pmem : i64, !llvm.ptr
    %pcpu = layout.addr %m, @metrics::@cpu[%i] : !llvm.ptr
    llvm.store %busy, %pcpu : i64, !llvm.ptr
    func.call @add_rates(%m, %now, %sw, %irq, %rx, %tx) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %i1 = arith.addi %i, %c1 : i64
    %nb = layout.constant @METRICS_BLOCK
    %full = arith.cmpi eq, %i1, %nb : i64
    %nring = layout.constant @METRICS_RING
    scf.if %full {
      %ring = layout.load %m, @metrics::@ring : !llvm.ptr -> !llvm.ptr
      %next = layout.load %m, @metrics::@ring_next : !llvm.ptr -> i64
      %bsz = layout.size @metrics_block
      %off = arith.muli %next, %bsz : i64
      %b = llvm.getelementptr %ring[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @encode_block(%m, %b) : (!llvm.ptr, !llvm.ptr) -> ()
      %n1 = arith.addi %next, %c1 : i64
      %n2 = arith.remui %n1, %nring : i64
      layout.store %n2, %m, @metrics::@ring_next : i64, !llvm.ptr
      %cnt = layout.load %m, @metrics::@ring_count : !llvm.ptr -> i64
      %cnt1 = arith.addi %cnt, %c1 : i64
      %cnt2 = arith.minui %cnt1, %nring : i64
      layout.store %cnt2, %m, @metrics::@ring_count : i64, !llvm.ptr
      layout.store %c0, %m, @metrics::@cur_n : i64, !llvm.ptr
    } else {
      layout.store %i1, %m, @metrics::@cur_n : i64, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Rate of counter column c (cumulative value v at time now) over the
  // interval since the previous sample, per second, into its sketch; then
  // v becomes the previous value.  Lock held.
  func.func private @add_rate(%m: !llvm.ptr, %c: i64, %v: i64, %dt: i64, %have: i1) {
    %c0 = arith.constant 0 : i64
    %sec = arith.constant 1000000000 : i64
    %pp = layout.addr %m, @metrics::@prev[%c] : !llvm.ptr
    scf.if %have {
      %p = llvm.load %pp : !llvm.ptr -> i64
      %d0 = arith.subi %v, %p : i64
      %d = arith.maxsi %d0, %c0 : i64
      %dn = arith.muli %d, %sec : i64
      %r = arith.divui %dn, %dt : i64
      %sk = layout.addr %m, @metrics::@rates[%c] : !llvm.ptr
      llvm.call @kll_add(%sk, %r) : (!llvm.ptr, i64) -> ()
    }
    llvm.store %v, %pp : i64, !llvm.ptr
    return
  }

  func.func private @add_rates(%m: !llvm.ptr, %now: i64, %sw: i64, %irq: i64, %rx: i64, %tx: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %hv = layout.load %m, @metrics::@have_prev : !llvm.ptr -> i64
    %pt = layout.load %m, @metrics::@prev_t : !llvm.ptr -> i64
    %dt0 = arith.subi %now, %pt : i64
    %dt = arith.maxsi %dt0, %c1 : i64
    %have = arith.cmpi ne, %hv, %c0 : i64
    func.call @add_rate(%m, %c0, %sw, %dt, %have) : (!llvm.ptr, i64, i64, i64, i1) -> ()
    func.call @add_rate(%m, %c1, %irq, %dt, %have) : (!llvm.ptr, i64, i64, i64, i1) -> ()
    func.call @add_rate(%m, %c2, %rx, %dt, %have) : (!llvm.ptr, i64, i64, i64, i1) -> ()
    func.call @add_rate(%m, %c3, %tx, %dt, %have) : (!llvm.ptr, i64, i64, i64, i1) -> ()
    layout.store %now, %m, @metrics::@prev_t : i64, !llvm.ptr
    layout.store %c1, %m, @metrics::@have_prev : i64, !llvm.ptr
    return
  }

  // Lateness bucket of ns: b = bit length of (us + 1), at most METRICS_HIST;
  // bucket b holds us in [2^(b-1) - 1, 2^b - 2].
  func.func private @bucket(%late: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c1000 = arith.constant 1000 : i64
    %us = arith.divui %late, %c1000 : i64
    %u1 = arith.addi %us, %c1 : i64
    %lz = math.ctlz %u1 : i64
    %b = arith.subi %c64, %lz : i64
    %h = layout.constant @METRICS_HIST
    %r = arith.minui %b, %h : i64
    return %r : i64
  }

  // One row per grid point of a 1 s work.periodic loop (an absolute grid
  // from the sampler's start; a late wake-up skips the points it missed).
  func.func private @sampler(%m: !llvm.ptr) attributes {work.continuation} {
    %c1 = arith.constant 1 : i64
    %sec = arith.constant 1000000000 : i64
    %h = layout.constant @METRICS_HIST
    %true = arith.constant true
    work.periodic every %sec {
    ^bb0(%k: i64, %late: i64):
      %now = llvm.call @monotonic_ns() : () -> i64
      %b = func.call @bucket(%late) : (i64) -> i64
      %lk = layout.addr %m, @metrics::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %tree = layout.addr %m, @metrics::@late : !llvm.ptr
      %e = llvm.call @bit_add(%tree, %h, %b, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      func.call @sample(%m, %now) : (!llvm.ptr, i64) -> ()
      work.periodic_next %true
    }
    return
  }

  func.func @metrics_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @state : !llvm.ptr
    %cur = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %running = llvm.icmp "ne" %cur, %null : !llvm.ptr
    %r = scf.if %running -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %msz = layout.size @metrics
      %bsz = layout.size @metrics_block
      %nring = layout.constant @METRICS_RING
      %rsz = arith.muli %bsz, %nring : i64
      %m = llvm.call @alloc_zeroed(%msz) : (i64) -> !llvm.ptr
      %ring = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
      %f0 = llvm.icmp "eq" %m, %null : !llvm.ptr
      %f1 = llvm.icmp "eq" %ring, %null : !llvm.ptr
      %oom = arith.ori %f0, %f1 : i1
      %r2 = scf.if %oom -> (i64) {
        llvm.call @free(%m) : (!llvm.ptr) -> ()
        llvm.call @free(%ring) : (!llvm.ptr) -> ()
        scf.yield %enomem : i64
      } else {
        layout.store %ring, %m, @metrics::@ring : !llvm.ptr, !llvm.ptr
        %ncol = layout.constant @METRICS_RATES
        %c1 = arith.constant 1 : i64
        %seed = native.rdtsc
        scf.for %c = %c0 to %ncol step %c1 : i64 {
          %sk = layout.addr %m, @metrics::@rates[%c] : !llvm.ptr
          %sd = arith.addi %seed, %c : i64
          llvm.call @kll_init(%sk, %sd) : (!llvm.ptr, i64) -> ()
        }
        // The sampler reads only m; readers find it through @state once
        // it runs.
        %ok = work.start @sampler(%m) batch
        %st = scf.if %ok -> (i64) {
          llvm.store %m, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
          scf.yield %c0 : i64
        } else {
          llvm.call @free(%ring) : (!llvm.ptr) -> ()
          llvm.call @free(%m) : (!llvm.ptr) -> ()
          scf.yield %enomem : i64
        }
        scf.yield %st : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  //===-- readers -------------------------------------------------------------===//

  func.func @metrics_history(%out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = layout.constant @METRICS_COLS
    %c8 = arith.constant 8 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @state : !llvm.ptr
    %m = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %m, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %nb = layout.constant @METRICS_BLOCK
      %nring = layout.constant @METRICS_RING
      %slots = arith.addi %nring, %c1 : i64
      %cap = arith.muli %slots, %nb : i64
      %ccap = arith.muli %cap, %c6 : i64
      %bytes = arith.muli %ccap, %c8 : i64
      %all = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %sizes = llvm.alloca %slots x i64 : (i64) -> !llvm.ptr
      %oom = llvm.icmp "eq" %all, %null : !llvm.ptr
      %r2 = scf.if %oom -> (i64) {
        scf.yield %enomem : i64
      } else {
        %lk = layout.addr %m, @metrics::@lock : !llvm.ptr
        %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
        %cnt = layout.load %m, @metrics::@ring_count : !llvm.ptr -> i64
        %next = layout.load %m, @metrics::@ring_next : !llvm.ptr -> i64
        %curn = layout.load %m, @metrics::@cur_n : !llvm.ptr -> i64
        %ring = layout.load %m, @metrics::@ring : !llvm.ptr -> !llvm.ptr
        // Row offsets of each encoded block and the raw block.
        scf.for %k = %c0 to %cnt step %c1 : i64 {
          func.call @st(%sizes, %k, %nb) : (!llvm.ptr, i64, i64) -> ()
        }
        func.call @st(%sizes, %cnt, %curn) : (!llvm.ptr, i64, i64) -> ()
        %parts = arith.addi %cnt, %c1 : i64
        %rows = llvm.call @scan_exclusive_i64(%sizes, %parts) : (!llvm.ptr, i64) -> i64
        // Oldest block: next - cnt (mod ring).
        %start0 = arith.addi %next, %nring : i64
        %start1 = arith.subi %start0, %cnt : i64
        %bsz = layout.size @metrics_block
        scf.for %k = %c0 to %cnt step %c1 : i64 {
          %s = arith.addi %start1, %k : i64
          %slot = arith.remui %s, %nring : i64
          %off = arith.muli %slot, %bsz : i64
          %b = llvm.getelementptr %ring[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %row = func.call @ld(%sizes, %k) : (!llvm.ptr, i64) -> i64
          func.call @decode_block(%b, %all, %cap, %row) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        }
        %rawrow = func.call @ld(%sizes, %cnt) : (!llvm.ptr, i64) -> i64
        %rawbytes = arith.muli %curn, %c8 : i64
        %c2 = arith.constant 2 : i64
        %c3 = arith.constant 3 : i64
        %c4 = arith.constant 4 : i64
        %c5 = arith.constant 5 : i64
        %src0 = layout.addr %m, @metrics::@t : !llvm.ptr
        %src1 = layout.addr %m, @metrics::@sw : !llvm.ptr
        %src2 = layout.addr %m, @metrics::@irq : !llvm.ptr
        %src3 = layout.addr %m, @metrics::@rx : !llvm.ptr
        %src4 = layout.addr %m, @metrics::@tx : !llvm.ptr
        %src5 = layout.addr %m, @metrics::@mem : !llvm.ptr
        %src6 = layout.addr %m, @metrics::@cpu : !llvm.ptr
        %c6c = arith.constant 6 : i64
        func.call @copy_col(%all, %cap, %c0, %rawrow, %src0, %rawbytes) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        func.call @copy_col(%all, %cap, %c1, %rawrow, %src1, %rawbytes) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        func.call @copy_col(%all, %cap, %c2, %rawrow, %src2, %rawbytes) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        func.call @copy_col(%all, %cap, %c3, %rawrow, %src3, %rawbytes) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        func.call @copy_col(%all, %cap, %c4, %rawrow, %src4, %rawbytes) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        func.call @copy_col(%all, %cap, %c5, %rawrow, %src5, %rawbytes) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        func.call @copy_col(%all, %cap, %c6c, %rawrow, %src6, %rawbytes) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
        // The newest `take` rows.
        %take = arith.minui %rows, %max : i64
        %first = arith.subi %rows, %take : i64
        %tbytes = arith.muli %take, %c8 : i64
        scf.for %c = %c0 to %c6 step %c1 : i64 {
          %so = arith.muli %c, %cap : i64
          %so2 = arith.addi %so, %first : i64
          %sp = llvm.getelementptr %all[%so2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %dof = arith.muli %c, %max : i64
          %dp = llvm.getelementptr %out[%dof] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %x = llvm.call @memcpy(%dp, %sp, %tbytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        llvm.call @free(%all) : (!llvm.ptr) -> ()
        scf.yield %take : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func private @copy_col(%all: !llvm.ptr, %cap: i64, %c: i64, %row: i64, %src: !llvm.ptr, %bytes: i64) {
    %o = arith.muli %c, %cap : i64
    %o2 = arith.addi %o, %row : i64
    %d = llvm.getelementptr %all[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %x = llvm.call @memcpy(%d, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  func.func @metrics_late_quantile(%permille: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c999 = arith.constant 999 : i64
    %c1000 = arith.constant 1000 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @state : !llvm.ptr
    %m = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %m, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %cm1 : i64
    } else {
      %h = layout.constant @METRICS_HIST
      %h1 = arith.addi %h, %c1 : i64
      %tree = layout.addr %m, @metrics::@late : !llvm.ptr
      %lk = layout.addr %m, @metrics::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %total = llvm.call @bit_prefix(%tree, %h, %h) : (!llvm.ptr, i64, i64) -> i64
      // need = ceil(total * permille / 1000), at least 1.
      %tp = arith.muli %total, %permille : i64
      %tp1 = arith.addi %tp, %c999 : i64
      %need0 = arith.divui %tp1, %c1000 : i64
      %need = arith.maxui %need0, %c1 : i64
      %b = scf.for %i = %c1 to %h1 step %c1 iter_args(%found = %c0) -> (i64) : i64 {
        %p = llvm.call @bit_prefix(%tree, %h, %i) : (!llvm.ptr, i64, i64) -> i64
        %enough = arith.cmpi uge, %p, %need : i64
        %unset = arith.cmpi eq, %found, %c0 : i64
        %take = arith.andi %enough, %unset : i1
        %f2 = arith.select %take, %i, %found : i64
        scf.yield %f2 : i64
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      %empty = arith.cmpi eq, %total, %c0 : i64
      %bound = arith.shli %c1, %b : i64
      %v = arith.select %empty, %cm1, %bound : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @metrics_rate_summary(%col: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c990 = arith.constant 990 : i64
    %c500 = arith.constant 500 : i64
    %c1000 = arith.constant 1000 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @state : !llvm.ptr
    %m = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %m, %null : !llvm.ptr
    %ncol = layout.constant @METRICS_RATES
    %bad = arith.cmpi uge, %col, %ncol : i64
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %r2 = scf.if %bad -> (i64) {
        scf.yield %einval : i64
      } else {
        %sk = layout.addr %m, @metrics::@rates[%col] : !llvm.ptr
        %lk = layout.addr %m, @metrics::@lock : !llvm.ptr
        %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
        %n = llvm.call @kll_count(%sk) : (!llvm.ptr) -> i64
        %some = arith.cmpi ne, %n, %c0 : i64
        scf.if %some {
          %q50 = llvm.call @kll_quantile(%sk, %c500) : (!llvm.ptr, i64) -> i64
          %q99 = llvm.call @kll_quantile(%sk, %c990) : (!llvm.ptr, i64) -> i64
          %qmx = llvm.call @kll_quantile(%sk, %c1000) : (!llvm.ptr, i64) -> i64
          %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
          llvm.store %q50, %out : i64, !llvm.ptr
          llvm.store %q99, %o1 : i64, !llvm.ptr
          llvm.store %qmx, %o2 : i64, !llvm.ptr
        }
        llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
        scf.yield %n : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func @metrics_late_over(%us: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1000 = arith.constant 1000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @state : !llvm.ptr
    %m = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %m, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %h = layout.constant @METRICS_HIST
      %ns = arith.muli %us, %c1000 : i64
      %b = func.call @bucket(%ns) : (i64) -> i64
      %b1 = arith.addi %b, %c1 : i64
      %tree = layout.addr %m, @metrics::@late : !llvm.ptr
      %lk = layout.addr %m, @metrics::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %over = arith.cmpi ugt, %b1, %h : i64
      %n = scf.if %over -> (i64) {
        scf.yield %c0 : i64
      } else {
        %v = llvm.call @bit_range(%tree, %h, %b1, %h) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %v : i64
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield %n : i64
    }
    return %r : i64
  }
}
