// GPU decode of typed i64 columns (store/tcol.mlir device choice,
// render/vkcompute.mlir, render/shaders/tcol.mlir; spec §41.4).
//
// test_venus_tcol_decode (case gpu-venus, its own scratch disk
//   "r0tcolgpu": the store tests that look for "r0store" keep skipping in
//   that case): two i64
//   columns written through obj_create_kind and read after a remount (no
//   chunk cached, so every chunk is a typed extent read in stored form):
//   A has 70 chunks and a partial one (576440 values: more than one GPU
//   run of at most 512 blocks), B two chunks and a short third (20384
//   values).  Block b's width cycles through 0, 64, 3, 17, 33, 1, 47, 12
//   (shifted per chunk, so every chunk holds a 64-bit block and still
//   encodes smaller than raw), its base is a negative 40-bit number (64-bit
//   blocks: raw random words).  For eight ranges (everything, empty
//   hi < lo, a single value of a 64-bit block, narrow / medium / wide
//   windows around values, the negative and the non-negative half) the
//   scan with the device forced to the GPU (tcol_device 2) returns exactly
//   the CPU's selection (tcol_device 1), which equals a brute-force scan;
//   the sums agree likewise (wrapping).  The GPU path must have run: the
//   GPU block and dispatch counters (tcol_device_stat 1, 3) grow, the CPU
//   block counter does not while forced.  Then five rounds each of
//   CPU and GPU scans and sums of A print their medians and spread, and
//   one scan and one sum under the automatic choice print which device the
//   cost model took with its per-block estimates (no timing is asserted:
//   the host is shared).
// test_venus_tcol_fallback (case gpu-venus, disk "r0tcolgpu"): with
//   the GPU forced and a run's wait bound set to 1 ns (vkc_set_wait), no
//   run's fence can signal in time: every window falls back to the CPU
//   (tcol_device_stat 11 grows, the GPU block counter does not), scans
//   and sums still equal brute force, and the device is not reset
//   (gpu_generation unchanged).  With the default bound restored, a
//   forced sum runs on the GPU again, with the same result, once the
//   abandoned run's fence has signalled (vkc_begin frees its slot),
//   within 10 s.
// test_venus_gpu_reset (case gpu-venus, disk "r0tcolgpu"): `gpu reset`
//   (virtio/gpu.mlir gpu_reset: the device reset through the virtio
//   core) prints the new generation, and gpu_generation changed.  The
//   compositor (started first if the kernel has not yet, and waited for
//   its first present) recovers: within 10 s it presents again with status 0,
//   still on its GPU renderer, whose context is a new one.  A forced GPU
//   column sum then rebuilds the compute context (its submission cost is
//   known again), runs on the GPU and equals the wrapping sum.
// test_store_tcol_dev_shell (case store): `obj col dev cpu` prints the
//   device line, the cost-model line and `gpu: none` (no Venus device in
//   that case); `obj col dev auto` restores the policy; a bad mode fails.
// test_venus_vkc_concurrent (case gpu-venus): runs of the compute
//   context (render/vkcompute.mlir) from eight spawned tasks at once,
//   six each, more than its VKC_SLOTS run slots, so tasks share slots and
//   wait for them.  Every run stages eight blocks of width 8 whose bytes
//   are all one per-task, per-round code p (so every code is p): block j
//   holds 1024 - 120 j values, even blocks with the predicate [p, p]
//   (every position matches), odd ones [p + 1, 255] (none does), and its
//   results must be exactly that bitmap and the sum n p.  Then
//     bench: vkc runs N serial_us S concurrent_us C max_in_flight M
//   the same 48 runs from one task and from the eight, and the most runs
//   seen between submission and result at once (one at a time before run
//   slots; not asserted: the host is shared).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @obj_create_kind(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_col_scan(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_col_sum(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @tcol_device(i64) -> i64
  llvm.func @tcol_device_stat(i64) -> i64
  llvm.func @vkc_set_wait(i64) -> i64
  llvm.func @vkc_get() -> !llvm.ptr
  llvm.func @vkc_put(!llvm.ptr)
  llvm.func @vkc_begin(!llvm.ptr) -> i64
  llvm.func @vkc_end(!llvm.ptr, i64)
  llvm.func @vkc_stage(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @vkc_run(!llvm.ptr, i64, i64) -> i64
  llvm.func @vkc_result(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @gpu_has_venus() -> i1
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.mlir.global internal constant @m_novenus("no Venus device\00")
  llvm.mlir.global internal constant @m_vbench("bench: vkc runs \00")
  llvm.mlir.global internal constant @m_vserial(" serial_us \00")
  llvm.mlir.global internal constant @m_vconc(" concurrent_us \00")
  llvm.mlir.global internal constant @m_vflight(" max_in_flight \00")
  llvm.mlir.global internal constant @m_vnl("\0A\00")
  // Runs between submission and result now, and the most seen at once.
  llvm.mlir.global internal @vkc_flight(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @vkc_maxflight(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @gpu_generation() -> i64
  llvm.func @compositor_stats(!llvm.ptr) -> i64
  llvm.func @compositor_renderer(!llvm.ptr) -> i64
  llvm.func @compositor_start() -> i64
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)

  llvm.mlir.global internal constant @s_disk("r0tcolgpu\00")
  llvm.mlir.global internal constant @m_fail("tcol gpu test: failed check \00")
  llvm.mlir.global internal constant @l_reset("gpu reset\00")
  llvm.mlir.global internal constant @p_reset("gpu: reset, generation \00")
  llvm.mlir.global internal constant @m_shfail("tcol dev shell test: failed check \00")
  llvm.mlir.global internal constant @widths(dense<[0, 64, 3, 17, 33, 1, 47, 12]> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal constant @m_time("tcol gpu: \00")
  llvm.mlir.global internal constant @m_med(" median \00")
  llvm.mlir.global internal constant @m_min(" us (min \00")
  llvm.mlir.global internal constant @m_max(" max \00")
  llvm.mlir.global internal constant @m_us(" us)\0A\00")
  llvm.mlir.global internal constant @n_cscan("cpu scan\00")
  llvm.mlir.global internal constant @n_gscan("gpu scan\00")
  llvm.mlir.global internal constant @n_csum("cpu sum\00")
  llvm.mlir.global internal constant @n_gsum("gpu sum\00")
  llvm.mlir.global internal constant @m_auto("tcol gpu: auto scan+sum took gpu blocks \00")
  llvm.mlir.global internal constant @m_autoc(", cpu blocks \00")
  llvm.mlir.global internal constant @m_est("; ns/block cpu scan \00")
  llvm.mlir.global internal constant @m_sum(" sum \00")
  llvm.mlir.global internal constant @m_gest(", gpu scan \00")
  llvm.mlir.global internal constant @m_sub(", submit \00")
  llvm.mlir.global internal constant @m_ns(" ns\0A\00")
  llvm.mlir.global internal constant @l_devcpu("obj col dev cpu\00")
  llvm.mlir.global internal constant @l_devauto("obj col dev auto\00")
  llvm.mlir.global internal constant @l_devbad("obj col dev fast\00")
  llvm.mlir.global internal constant @o_devcpu("device cpu: gpu \00")
  llvm.mlir.global internal constant @o_devauto("device auto: gpu \00")
  llvm.mlir.global internal constant @o_nogpu("gpu: none\0A\00")

  // ---- helpers ----------------------------------------------------------------
  func.func private @at(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %q : !llvm.ptr
  }
  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = func.call @at(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @xs(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }
  // n values; block b = i / 1024 has width widths[(b + b / 8) mod 8] over
  // a negative 40-bit base (header).
  func.func private @gen(%buf: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %m40 = arith.constant 1099511627775 : i64
    %wt = llvm.mlir.addressof @widths : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %y = func.call @xs(%x) : (i64) -> i64
      %b = arith.shrui %i, %c10 : i64
      %b8 = arith.shrui %b, %c3 : i64
      %k0 = arith.addi %b, %b8 : i64
      %k = arith.andi %k0, %c7 : i64
      %w = func.call @ld(%wt, %k) : (!llvm.ptr, i64) -> i64
      %bs0 = arith.addi %b, %seed : i64
      %bs = func.call @xs(%bs0) : (i64) -> i64
      %bm = arith.andi %bs, %m40 : i64
      %base = arith.subi %c0, %bm : i64
      %wc = arith.minui %w, %c63 : i64
      %one = arith.shli %c1, %wc : i64
      %mask = arith.subi %one, %c1 : i64
      %code = arith.andi %y, %mask : i64
      %v0 = arith.addi %base, %code : i64
      %full = arith.cmpi eq, %w, %c64 : i64
      %v = arith.select %full, %y, %v0 : i64
      %p = func.call @at(%buf, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %v, %p : i64, !llvm.ptr
      scf.yield %y : i64
    }
    return
  }
  // Brute-force matches of [lo, hi] over ref (n values) into bf.
  func.func private @brute(%ref: !llvm.ptr, %n: i64, %lo: i64, %hi: i64, %bf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %v = func.call @ld(%ref, %i) : (!llvm.ptr, i64) -> i64
      %a = arith.cmpi sge, %v, %lo : i64
      %b = arith.cmpi sle, %v, %hi : i64
      %in = arith.andi %a, %b : i1
      %k2 = scf.if %in -> (i64) {
        %p = func.call @at(%bf, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %i, %p : i64, !llvm.ptr
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      } else {
        scf.yield %k : i64
      }
      scf.yield %k2 : i64
    }
    return %r : i64
  }
  // k selections at a and b are equal.
  func.func private @same(%a: !llvm.ptr, %b: !llvm.ptr, %k: i64) -> i1 {
    %c8 = arith.constant 8 : i64
    %z32 = arith.constant 0 : i32
    %nb = arith.muli %k, %c8 : i64
    %m = llvm.call @memcmp(%a, %b, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %r = arith.cmpi eq, %m, %z32 : i32
    return %r : i1
  }
  // Wrapping sum of n values.
  func.func private @wsum(%ref: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %v = func.call @ld(%ref, %i) : (!llvm.ptr, i64) -> i64
      %a2 = arith.addi %a, %v : i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }
  // Range r (0..7) of the header over ref (n values): (lo, hi).
  func.func private @range(%ref: !llvm.ptr, %n: i64, %r: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %imin = arith.constant -9223372036854775808 : i64
    %imax = arith.constant 9223372036854775807 : i64
    // Positions inside a 64-bit block (block 1) and a 33-bit block (4).
    %p64 = arith.constant 1500 : i64
    %p33 = arith.constant 4444 : i64
    %v64 = func.call @ld(%ref, %p64) : (!llvm.ptr, i64) -> i64
    %v33 = func.call @ld(%ref, %p33) : (!llvm.ptr, i64) -> i64
    %s12 = arith.constant 4096 : i64
    %s30 = arith.constant 1073741824 : i64
    %s36 = arith.constant 68719476736 : i64
    %ri = arith.index_cast %r : i64 to index
    %x:2 = scf.index_switch %ri -> i64, i64
    case 0 {
      scf.yield %imin, %imax : i64, i64
    }
    case 1 {
      %h = arith.subi %v33, %c1 : i64
      scf.yield %v33, %h : i64, i64
    }
    case 2 {
      scf.yield %v64, %v64 : i64, i64
    }
    case 3 {
      %l = arith.subi %v33, %s12 : i64
      %h = arith.addi %v33, %s12 : i64
      scf.yield %l, %h : i64, i64
    }
    case 4 {
      %l = arith.subi %v33, %s30 : i64
      %h = arith.addi %v33, %s30 : i64
      scf.yield %l, %h : i64, i64
    }
    case 5 {
      %l = arith.subi %v33, %s36 : i64
      %h = arith.addi %v33, %s36 : i64
      scf.yield %l, %h : i64, i64
    }
    case 6 {
      %m1 = arith.constant -1 : i64
      scf.yield %imin, %m1 : i64, i64
    }
    default {
      scf.yield %c0, %imax : i64, i64
    }
    return %x#0, %x#1 : i64, i64
  }
  // Scan of column id on device dev (1 cpu, 2 gpu) into sel (room n):
  // matches | err.
  func.func private @scan_on(%st: !llvm.ptr, %id: i64, %dev: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %n: i64) -> i64 {
    %o = llvm.call @tcol_device(%dev) : (i64) -> i64
    %k = llvm.call @obj_col_scan(%st, %id, %lo, %hi, %sel, %n) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %k : i64
  }
  func.func private @sum_on(%st: !llvm.ptr, %id: i64, %dev: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %o = llvm.call @tcol_device(%dev) : (i64) -> i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %k = llvm.call @obj_col_sum(%st, %id, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v = llvm.load %out : !llvm.ptr -> i64
    return %k, %v : i64, i64
  }
  // Every range of column id (ref, n values): GPU selection = CPU
  // selection = brute force; GPU sum = CPU sum = wrapping sum.  Failures
  // reported from check number `tag`.
  func.func private @agree(%st: !llvm.ptr, %id: i64, %ref: !llvm.ptr, %n: i64, %acc: i64, %tag: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %nb = arith.muli %n, %c8 : i64
    %sc = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %sg = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %bf = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %r = scf.for %q = %c0 to %c8 step %c1 iter_args(%a = %acc) -> (i64) : i64 {
      %lh:2 = func.call @range(%ref, %n, %q) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %kc = func.call @scan_on(%st, %id, %c1, %lh#0, %lh#1, %sc, %n) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %kg = func.call @scan_on(%st, %id, %c2, %lh#0, %lh#1, %sg, %n) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %kb = func.call @brute(%ref, %n, %lh#0, %lh#1, %bf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %t0 = arith.muli %q, %c10 : i64
      %t = arith.addi %tag, %t0 : i64
      %a1 = llvm.call @t_expect_eq(%a, %kc, %kb, %t) : (i64, i64, i64, i64) -> i64
      %t1 = arith.addi %t, %c1 : i64
      %a2 = llvm.call @t_expect_eq(%a1, %kg, %kb, %t1) : (i64, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %a2, %c0 : i64
      %a3 = scf.if %ok -> (i64) {
        %e1 = func.call @same(%sc, %bf, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %e2 = func.call @same(%sg, %bf, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %t2 = arith.addi %t, %c2 : i64
        %b1 = llvm.call @t_expect(%a2, %e1, %t2) : (i64, i1, i64) -> i64
        %t3 = arith.addi %t2, %c1 : i64
        %b2 = llvm.call @t_expect(%b1, %e2, %t3) : (i64, i1, i64) -> i64
        %last = arith.cmpi eq, %q, %c7 : i64
        %b3 = scf.if %last -> (i64) {
          %c13 = arith.constant 13 : i64
          %c112 = arith.constant 112 : i64
          %neg = arith.constant -1 : i8
          %m1 = arith.constant -1 : i64
          %clear = llvm.call @memset(%sg, %neg, %c112) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          %limited = func.call @scan_on(%st, %id, %c2, %lh#0, %lh#1, %sg, %c13) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
          %t4 = arith.addi %t3, %c1 : i64
          %z1 = llvm.call @t_expect_eq(%b2, %limited, %kb, %t4) : (i64, i64, i64, i64) -> i64
          %prefix = func.call @same(%sg, %bf, %c13) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          %t5 = arith.addi %t4, %c1 : i64
          %z2 = llvm.call @t_expect(%z1, %prefix, %t5) : (i64, i1, i64) -> i64
          %after = func.call @ld(%sg, %c13) : (!llvm.ptr, i64) -> i64
          %t6 = arith.addi %t5, %c1 : i64
          %z3 = llvm.call @t_expect_eq(%z2, %after, %m1, %t6) : (i64, i64, i64, i64) -> i64
          scf.yield %z3 : i64
        } else {
          scf.yield %b2 : i64
        }
        scf.yield %b3 : i64
      } else {
        scf.yield %a2 : i64
      }
      scf.yield %a3 : i64
    }
    %ws = func.call @wsum(%ref, %n) : (!llvm.ptr, i64) -> i64
    %uc:2 = func.call @sum_on(%st, %id, %c1) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %ug:2 = func.call @sum_on(%st, %id, %c2) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %t80 = arith.constant 80 : i64
    %ts = arith.addi %tag, %t80 : i64
    %s1 = llvm.call @t_expect_eq(%r, %uc#0, %n, %ts) : (i64, i64, i64, i64) -> i64
    %ts1 = arith.addi %ts, %c1 : i64
    %s2 = llvm.call @t_expect_eq(%s1, %ug#0, %n, %ts1) : (i64, i64, i64, i64) -> i64
    %ts2 = arith.addi %ts1, %c1 : i64
    %s3 = llvm.call @t_expect_eq(%s2, %uc#1, %ws, %ts2) : (i64, i64, i64, i64) -> i64
    %ts3 = arith.addi %ts2, %c1 : i64
    %s4 = llvm.call @t_expect_eq(%s3, %ug#1, %ws, %ts3) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%sg) : (!llvm.ptr) -> ()
    llvm.call @free(%bf) : (!llvm.ptr) -> ()
    return %s4 : i64
  }
  // The median of the 5 values at v (sorted in place), with min and max.
  func.func private @med5(%v: !llvm.ptr) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    scf.for %i = %c1 to %c5 step %c1 : i64 {
      scf.for %j = %c0 to %i step %c1 : i64 {
        %pj = func.call @at(%v, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %pi = func.call @at(%v, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %a = llvm.load %pj : !llvm.ptr -> i64
        %b = llvm.load %pi : !llvm.ptr -> i64
        %lo = arith.minsi %a, %b : i64
        %hi = arith.maxsi %a, %b : i64
        llvm.store %lo, %pj : i64, !llvm.ptr
        llvm.store %hi, %pi : i64, !llvm.ptr
      }
    }
    %mn = func.call @ld(%v, %c0) : (!llvm.ptr, i64) -> i64
    %md = func.call @ld(%v, %c2) : (!llvm.ptr, i64) -> i64
    %mx = func.call @ld(%v, %c4) : (!llvm.ptr, i64) -> i64
    return %md, %mn, %mx : i64, i64, i64
  }
  // Five timed rounds of a scan (op 0, range 5) or sum (1) of column id on
  // device dev, printed as "tcol gpu: <name> median <us> us (min <us> max
  // <us> us)".
  func.func private @timed(%st: !llvm.ptr, %id: i64, %ref: !llvm.ptr, %n: i64, %dev: i64, %op: i64, %sel: !llvm.ptr, %name: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %k1000 = arith.constant 1000 : i64
    %lh:2 = func.call @range(%ref, %n, %c5) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %ts = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c5 step %c1 : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %scan = arith.cmpi eq, %op, %c0 : i64
      scf.if %scan {
        %k = func.call @scan_on(%st, %id, %dev, %lh#0, %lh#1, %sel, %n) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      } else {
        %s:2 = func.call @sum_on(%st, %id, %dev) : (!llvm.ptr, i64, i64) -> (i64, i64)
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %us = arith.divui %dt, %k1000 : i64
      %p = func.call @at(%ts, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %us, %p : i64, !llvm.ptr
    }
    %m:3 = func.call @med5(%ts) : (!llvm.ptr) -> (i64, i64, i64)
    %a = llvm.mlir.addressof @m_time : !llvm.ptr
    %b = llvm.mlir.addressof @m_med : !llvm.ptr
    %c = llvm.mlir.addressof @m_min : !llvm.ptr
    %d = llvm.mlir.addressof @m_max : !llvm.ptr
    %e = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%a) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    llvm.call @puts(%b) : (!llvm.ptr) -> ()
    llvm.call @putu64(%m#0) : (i64) -> ()
    llvm.call @puts(%c) : (!llvm.ptr) -> ()
    llvm.call @putu64(%m#1) : (i64) -> ()
    llvm.call @puts(%d) : (!llvm.ptr) -> ()
    llvm.call @putu64(%m#2) : (i64) -> ()
    llvm.call @puts(%e) : (!llvm.ptr) -> ()
    return
  }
  // An i64 column of n generated values (seed), synced: (id, values).
  func.func private @column(%st: !llvm.ptr, %n: i64, %seed: i64) -> (i64, !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %nb = arith.muli %n, %c8 : i64
    %ref = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    func.call @gen(%ref, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    %ki = layout.constant @ASSET_COL_I64
    %id = llvm.call @obj_create_kind(%st, %c1, %ki, %ref, %nb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %id, %ref : i64, !llvm.ptr
  }

  // ---- tests ----------------------------------------------------------------------
  func.func @test_venus_tcol_decode() -> i64 attributes {test.cases = "gpu-venus", test.timeout_ms = 300000 : i64} {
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
    %t = arith.constant true
    %na = arith.constant 576440 : i64
    %nbv = arith.constant 20384 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %fr = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %a0 = llvm.call @t_expect_eq(%c0, %fr, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %fresh = arith.cmpi eq, %fr, %c0 : i64
    %r = scf.if %fresh -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %sa = arith.constant 7340033 : i64
      %sb = arith.constant 424243 : i64
      %ca:2 = func.call @column(%st, %na, %sa) : (!llvm.ptr, i64, i64) -> (i64, !llvm.ptr)
      %cb:2 = func.call @column(%st, %nbv, %sb) : (!llvm.ptr, i64, i64) -> (i64, !llvm.ptr)
      %ida = arith.cmpi sgt, %ca#0, %c0 : i64
      %idb = arith.cmpi sgt, %cb#0, %c0 : i64
      %a1 = llvm.call @t_expect(%a0, %ida, %c2) : (i64, i1, i64) -> i64
      %a2 = llvm.call @t_expect(%a1, %idb, %c3) : (i64, i1, i64) -> i64
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %a3 = llvm.call @t_expect_eq(%a2, %rm, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      // The GPU is there (gpu-venus): its submission cost is known.
      %sub = llvm.call @tcol_device_stat(%c8) : (i64) -> i64
      %hasg = arith.cmpi sgt, %sub, %c0 : i64
      %a4 = llvm.call @t_expect(%a3, %hasg, %c5) : (i64, i1, i64) -> i64
      %g0 = llvm.call @tcol_device_stat(%c1) : (i64) -> i64
      %d0 = llvm.call @tcol_device_stat(%c3) : (i64) -> i64
      %k100 = arith.constant 100 : i64
      %k200 = arith.constant 200 : i64
      %b1 = func.call @agree(%st2, %ca#0, %ca#1, %na, %a4, %k100) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
      %b2 = func.call @agree(%st2, %cb#0, %cb#1, %nbv, %b1, %k200) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
      %g1 = llvm.call @tcol_device_stat(%c1) : (i64) -> i64
      %d1 = llvm.call @tcol_device_stat(%c3) : (i64) -> i64
      %gg = arith.cmpi sgt, %g1, %g0 : i64
      %dd = arith.cmpi sgt, %d1, %d0 : i64
      %b3 = llvm.call @t_expect(%b2, %gg, %c6) : (i64, i1, i64) -> i64
      %b4 = llvm.call @t_expect(%b3, %dd, %c7) : (i64, i1, i64) -> i64
      // Forced to the GPU, no i64 block is decoded on the CPU.
      %cc0 = llvm.call @tcol_device_stat(%c2) : (i64) -> i64
      %c8b = arith.constant 8 : i64
      %nbs = arith.muli %na, %c8b : i64
      %sel = llvm.call @alloc(%nbs) : (i64) -> !llvm.ptr
      %lh:2 = func.call @range(%ca#1, %na, %c5) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %kg = func.call @scan_on(%st2, %ca#0, %c2, %lh#0, %lh#1, %sel, %na) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %sg:2 = func.call @sum_on(%st2, %ca#0, %c2) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %cc1 = llvm.call @tcol_device_stat(%c2) : (i64) -> i64
      %b5 = llvm.call @t_expect_eq(%b4, %cc1, %cc0, %c9) : (i64, i64, i64, i64) -> i64
      // Timings (printed, not asserted).
      %ncs = llvm.mlir.addressof @n_cscan : !llvm.ptr
      %ngs = llvm.mlir.addressof @n_gscan : !llvm.ptr
      %ncu = llvm.mlir.addressof @n_csum : !llvm.ptr
      %ngu = llvm.mlir.addressof @n_gsum : !llvm.ptr
      func.call @timed(%st2, %ca#0, %ca#1, %na, %c1, %c0, %sel, %ncs) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      func.call @timed(%st2, %ca#0, %ca#1, %na, %c2, %c0, %sel, %ngs) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      func.call @timed(%st2, %ca#0, %ca#1, %na, %c1, %c1, %sel, %ncu) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      func.call @timed(%st2, %ca#0, %ca#1, %na, %c2, %c1, %sel, %ngu) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      // The automatic choice on the large column.
      %ga = llvm.call @tcol_device_stat(%c1) : (i64) -> i64
      %ca0 = llvm.call @tcol_device_stat(%c2) : (i64) -> i64
      %ka = func.call @scan_on(%st2, %ca#0, %c0, %lh#0, %lh#1, %sel, %na) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %su:2 = func.call @sum_on(%st2, %ca#0, %c0) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %b6 = llvm.call @t_expect_eq(%b5, %ka, %kg, %c9) : (i64, i64, i64, i64) -> i64
      %b7 = llvm.call @t_expect_eq(%b6, %su#1, %sg#1, %c9) : (i64, i64, i64, i64) -> i64
      %gb = llvm.call @tcol_device_stat(%c1) : (i64) -> i64
      %cb1 = llvm.call @tcol_device_stat(%c2) : (i64) -> i64
      %dg = arith.subi %gb, %ga : i64
      %dc = arith.subi %cb1, %ca0 : i64
      %e4 = llvm.call @tcol_device_stat(%c4) : (i64) -> i64
      %e5 = llvm.call @tcol_device_stat(%c5) : (i64) -> i64
      %e6 = llvm.call @tcol_device_stat(%c6) : (i64) -> i64
      %e7 = llvm.call @tcol_device_stat(%c7) : (i64) -> i64
      %m1 = llvm.mlir.addressof @m_auto : !llvm.ptr
      %m2 = llvm.mlir.addressof @m_autoc : !llvm.ptr
      %m3 = llvm.mlir.addressof @m_est : !llvm.ptr
      %m4 = llvm.mlir.addressof @m_sum : !llvm.ptr
      %m5 = llvm.mlir.addressof @m_gest : !llvm.ptr
      %m6 = llvm.mlir.addressof @m_sub : !llvm.ptr
      %m7 = llvm.mlir.addressof @m_ns : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%dg) : (i64) -> ()
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%dc) : (i64) -> ()
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      llvm.call @putu64(%e4) : (i64) -> ()
      llvm.call @puts(%m4) : (!llvm.ptr) -> ()
      llvm.call @putu64(%e5) : (i64) -> ()
      llvm.call @puts(%m5) : (!llvm.ptr) -> ()
      llvm.call @putu64(%e6) : (i64) -> ()
      llvm.call @puts(%m4) : (!llvm.ptr) -> ()
      llvm.call @putu64(%e7) : (i64) -> ()
      llvm.call @puts(%m6) : (!llvm.ptr) -> ()
      llvm.call @putu64(%sub) : (i64) -> ()
      llvm.call @puts(%m7) : (!llvm.ptr) -> ()
      %o = llvm.call @tcol_device(%c0) : (i64) -> i64
      llvm.call @free(%sel) : (!llvm.ptr) -> ()
      llvm.call @free(%ca#1) : (!llvm.ptr) -> ()
      llvm.call @free(%cb#1) : (!llvm.ptr) -> ()
      %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      scf.yield %b7 : i64
    } else {
      scf.yield %a0 : i64
    }
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @stt_say(%mf, %r) : (!llvm.ptr, i64) -> ()
    }
    return %r : i64
  }

  // Output out (len bytes) starts with the string p.
  func.func @test_venus_tcol_fallback() -> i64 attributes {test.cases = "gpu-venus", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c11 = arith.constant 11 : i64
    %t = arith.constant true
    %n = arith.constant 20384 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %fr = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %a0 = llvm.call @t_expect_eq(%c0, %fr, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %fresh = arith.cmpi eq, %fr, %c0 : i64
    %r = scf.if %fresh -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %seed = arith.constant 99991 : i64
      %col:2 = func.call @column(%st, %n, %seed) : (!llvm.ptr, i64, i64) -> (i64, !llvm.ptr)
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %a1 = llvm.call @t_expect_eq(%a0, %rm, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      // The context is built (setup waits its own default bound).
      %c8s = arith.constant 8 : i64
      %sub = llvm.call @tcol_device_stat(%c8s) : (i64) -> i64
      %hasg = arith.cmpi sgt, %sub, %c0 : i64
      %c10 = arith.constant 10 : i64
      %a1g = llvm.call @t_expect(%a1, %hasg, %c10) : (i64, i1, i64) -> i64
      %gen0 = llvm.call @gpu_generation() : () -> i64
      %fb0 = llvm.call @tcol_device_stat(%c11) : (i64) -> i64
      %g0 = llvm.call @tcol_device_stat(%c1) : (i64) -> i64
      // Every run abandoned at once: the CPU answers.
      %o1 = llvm.call @vkc_set_wait(%c1) : (i64) -> i64
      %o2 = llvm.call @tcol_device(%c2) : (i64) -> i64
      %nb = arith.constant 163072 : i64
      %sel = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %bf = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %lo = arith.constant -9223372036854775808 : i64
      %hi = arith.constant 9223372036854775807 : i64
      %k = llvm.call @obj_col_scan(%st2, %col#0, %lo, %hi, %sel, %n) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      %kb = func.call @brute(%col#1, %n, %lo, %hi, %bf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a2 = llvm.call @t_expect_eq(%a1g, %k, %kb, %c3) : (i64, i64, i64, i64) -> i64
      %same = func.call @same(%sel, %bf, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %same, %c4) : (i64, i1, i64) -> i64
      %u:2 = func.call @sum_on(%st2, %col#0, %c2) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %ws = func.call @wsum(%col#1, %n) : (!llvm.ptr, i64) -> i64
      %c5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect_eq(%a3, %u#1, %ws, %c5) : (i64, i64, i64, i64) -> i64
      %fb1 = llvm.call @tcol_device_stat(%c11) : (i64) -> i64
      %g1 = llvm.call @tcol_device_stat(%c1) : (i64) -> i64
      %fell = arith.cmpi sgt, %fb1, %fb0 : i64
      %c6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect(%a4, %fell, %c6) : (i64, i1, i64) -> i64
      %c7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect_eq(%a5, %g1, %g0, %c7) : (i64, i64, i64, i64) -> i64
      // No device reset.
      %gen1 = llvm.call @gpu_generation() : () -> i64
      %c8 = arith.constant 8 : i64
      %a7 = llvm.call @t_expect_eq(%a6, %gen1, %gen0, %c8) : (i64, i64, i64, i64) -> i64
      // The default bound again: once the abandoned run has signalled,
      // forced scans run on the GPU.
      %o3 = llvm.call @vkc_set_wait(%c0) : (i64) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %limit = arith.constant 10000000000 : i64
      %back = scf.while (%done = %c0) : (i64) -> i64 {
        %now = llvm.call @monotonic_ns() : () -> i64
        %el = arith.subi %now, %t0 : i64
        %time = arith.cmpi ult, %el, %limit : i64
        %notyet = arith.cmpi eq, %done, %c0 : i64
        %go = arith.andi %time, %notyet : i1
        scf.condition(%go) %done : i64
      } do {
      ^bb0(%d: i64):
        // A sum: every block with codes is GPU work (a full-range scan
        // would be decided by the summaries alone).
        %uu:2 = func.call @sum_on(%st2, %col#0, %c2) : (!llvm.ptr, i64, i64) -> (i64, i64)
        %gx = llvm.call @tcol_device_stat(%c1) : (i64) -> i64
        %grew = arith.cmpi sgt, %gx, %g1 : i64
        %okk = arith.cmpi eq, %uu#1, %ws : i64
        %both = arith.andi %grew, %okk : i1
        %v = arith.extui %both : i1 to i64
        scf.yield %v : i64
      }
      %c9 = arith.constant 9 : i64
      %a8 = llvm.call @t_expect_eq(%a7, %back, %c1, %c9) : (i64, i64, i64, i64) -> i64
      %o4 = llvm.call @tcol_device(%c0) : (i64) -> i64
      llvm.call @free(%sel) : (!llvm.ptr) -> ()
      llvm.call @free(%bf) : (!llvm.ptr) -> ()
      llvm.call @free(%col#1) : (!llvm.ptr) -> ()
      %um = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a8, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a8) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a8 : i64
    } else {
      scf.yield %a0 : i64
    }
    return %r : i64
  }

  func.func private @starts(%out: !llvm.ptr, %len: i64, %p: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %n = scf.while (%i = %c0) : (i64) -> i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %q : !llvm.ptr -> i8
      %more = arith.cmpi ne, %ch, %z8 : i8
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %fits = arith.cmpi ule, %n, %len : i64
    %r = scf.if %fits -> (i1) {
      %m = llvm.call @memcmp(%out, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %e = arith.cmpi eq, %m, %z32 : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }
  // Output out (len bytes) ends with the string p of n bytes.
  func.func private @ends(%out: !llvm.ptr, %len: i64, %p: !llvm.ptr, %n: i64) -> i1 {
    %fits = arith.cmpi ule, %n, %len : i64
    %r = scf.if %fits -> (i1) {
      %o = arith.subi %len, %n : i64
      %q = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcmp(%q, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %e = arith.cmpi eq, %m, %z32 : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @test_venus_gpu_reset() -> i64 attributes {test.cases = "gpu-venus", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %t = arith.constant true
    %n = arith.constant 20384 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %fr = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %a0 = llvm.call @t_expect_eq(%c0, %fr, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %fresh = arith.cmpi eq, %fr, %c0 : i64
    %r = scf.if %fresh -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %seed = arith.constant 271828 : i64
      %col:2 = func.call @column(%st, %n, %seed) : (!llvm.ptr, i64, i64) -> (i64, !llvm.ptr)
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %a1 = llvm.call @t_expect_eq(%a0, %rm, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      // Before: a compute context and the compositor's GPU renderer.
      %sub0 = llvm.call @tcol_device_stat(%c8) : (i64) -> i64
      %hasg = arith.cmpi sgt, %sub0, %c0 : i64
      %a2 = llvm.call @t_expect(%a1, %hasg, %c3) : (i64, i1, i64) -> i64
      // The compositor runs (started here when the tests run before the
      // kernel starts it; -EBUSY: already running) and has presented.
      %cst = llvm.call @compositor_start() : () -> i64
      %cs = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %tw = llvm.call @monotonic_ns() : () -> i64
      %wl = arith.constant 10000000000 : i64
      %up = scf.while (%done = %c0) : (i64) -> i64 {
        %now = llvm.call @monotonic_ns() : () -> i64
        %el = arith.subi %now, %tw : i64
        %time = arith.cmpi ult, %el, %wl : i64
        %notyet = arith.cmpi eq, %done, %c0 : i64
        %go = arith.andi %time, %notyet : i1
        scf.condition(%go) %done : i64
      } do {
      ^bb0(%d: i64):
        %sx = llvm.call @compositor_stats(%cs) : (!llvm.ptr) -> i64
        %px = llvm.load %cs : !llvm.ptr -> i64
        %one = arith.cmpi ugt, %px, %c0 : i64
        %okx = arith.cmpi eq, %sx, %c0 : i64
        %b = arith.andi %one, %okx : i1
        %v = arith.extui %b : i1 to i64
        scf.yield %v : i64
      }
      %c13 = arith.constant 13 : i64
      %a2b = llvm.call @t_expect_eq(%a2, %up, %c1, %c13) : (i64, i64, i64, i64) -> i64
      %rs = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %kind0 = llvm.call @compositor_renderer(%rs) : (!llvm.ptr) -> i64
      %ctxp = llvm.getelementptr %rs[4] : (!llvm.ptr) -> !llvm.ptr, i64
      %ctx0 = llvm.load %ctxp : !llvm.ptr -> i64
      %a3 = llvm.call @t_expect_eq(%a2b, %kind0, %c1, %c4) : (i64, i64, i64, i64) -> i64
      %gen0 = llvm.call @gpu_generation() : () -> i64
      %s0 = llvm.call @compositor_stats(%cs) : (!llvm.ptr) -> i64
      %p0 = llvm.load %cs : !llvm.ptr -> i64
      // The reset, through the shell.
      %ob = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
      %lr = llvm.mlir.addressof @l_reset : !llvm.ptr
      %sh:2 = func.call @t_sh_capture(%lr, %ob, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %c5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect_eq(%a3, %sh#0, %c0, %c5) : (i64, i64, i64, i64) -> i64
      %pr = llvm.mlir.addressof @p_reset : !llvm.ptr
      %said = func.call @starts(%ob, %sh#1, %pr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %c6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect(%a4, %said, %c6) : (i64, i1, i64) -> i64
      %gen1 = llvm.call @gpu_generation() : () -> i64
      %moved = arith.cmpi ne, %gen1, %gen0 : i64
      %c7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect(%a5, %moved, %c7) : (i64, i1, i64) -> i64
      // The compositor presents again (status 0) on a new GPU context.
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %limit = arith.constant 10000000000 : i64
      %back = scf.while (%done = %c0) : (i64) -> i64 {
        %now = llvm.call @monotonic_ns() : () -> i64
        %el = arith.subi %now, %t0 : i64
        %time = arith.cmpi ult, %el, %limit : i64
        %notyet = arith.cmpi eq, %done, %c0 : i64
        %go = arith.andi %time, %notyet : i1
        scf.condition(%go) %done : i64
      } do {
      ^bb0(%d: i64):
        %sx = llvm.call @compositor_stats(%cs) : (!llvm.ptr) -> i64
        %px = llvm.load %cs : !llvm.ptr -> i64
        %lsp = llvm.getelementptr %cs[4] : (!llvm.ptr) -> !llvm.ptr, i64
        %ls = llvm.load %lsp : !llvm.ptr -> i64
        %kx = llvm.call @compositor_renderer(%rs) : (!llvm.ptr) -> i64
        %cx = llvm.load %ctxp : !llvm.ptr -> i64
        %more = arith.cmpi ugt, %px, %p0 : i64
        %okst = arith.cmpi eq, %ls, %c0 : i64
        %gpu = arith.cmpi eq, %kx, %c1 : i64
        %newc = arith.cmpi ne, %cx, %ctx0 : i64
        %b0 = arith.andi %more, %okst : i1
        %b1 = arith.andi %gpu, %newc : i1
        %b = arith.andi %b0, %b1 : i1
        %v = arith.extui %b : i1 to i64
        scf.yield %v : i64
      }
      %c9 = arith.constant 9 : i64
      %a7 = llvm.call @t_expect_eq(%a6, %back, %c1, %c9) : (i64, i64, i64, i64) -> i64
      // A forced GPU sum rebuilds the compute context.
      %g0 = llvm.call @tcol_device_stat(%c1) : (i64) -> i64
      %u:2 = func.call @sum_on(%st2, %col#0, %c2) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %ws = func.call @wsum(%col#1, %n) : (!llvm.ptr, i64) -> i64
      %c10 = arith.constant 10 : i64
      %a8 = llvm.call @t_expect_eq(%a7, %u#1, %ws, %c10) : (i64, i64, i64, i64) -> i64
      %g1 = llvm.call @tcol_device_stat(%c1) : (i64) -> i64
      %ran = arith.cmpi sgt, %g1, %g0 : i64
      %c11 = arith.constant 11 : i64
      %a9 = llvm.call @t_expect(%a8, %ran, %c11) : (i64, i1, i64) -> i64
      %sub1 = llvm.call @tcol_device_stat(%c8) : (i64) -> i64
      %rebuilt = arith.cmpi sgt, %sub1, %c0 : i64
      %c12 = arith.constant 12 : i64
      %a10 = llvm.call @t_expect(%a9, %rebuilt, %c12) : (i64, i1, i64) -> i64
      %o4 = llvm.call @tcol_device(%c0) : (i64) -> i64
      llvm.call @free(%ob) : (!llvm.ptr) -> ()
      llvm.call @free(%col#1) : (!llvm.ptr) -> ()
      %um = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a10, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a10) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a10 : i64
    } else {
      scf.yield %a0 : i64
    }
    return %r : i64
  }

  func.func @test_store_tcol_dev_shell() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c512 = arith.constant 512 : i64
    %buf = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %lc = llvm.mlir.addressof @l_devcpu : !llvm.ptr
    %r1:2 = func.call @t_sh_capture(%lc, %buf, %c512) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %a1 = llvm.call @t_expect_eq(%c0, %r1#0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %pc = llvm.mlir.addressof @o_devcpu : !llvm.ptr
    %e1 = func.call @starts(%buf, %r1#1, %pc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a2 = llvm.call @t_expect(%a1, %e1, %c2) : (i64, i1, i64) -> i64
    %pn = llvm.mlir.addressof @o_nogpu : !llvm.ptr
    %e2 = func.call @ends(%buf, %r1#1, %pn, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a3 = llvm.call @t_expect(%a2, %e2, %c3) : (i64, i1, i64) -> i64
    %la = llvm.mlir.addressof @l_devauto : !llvm.ptr
    %r2:2 = func.call @t_sh_capture(%la, %buf, %c512) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %pa = llvm.mlir.addressof @o_devauto : !llvm.ptr
    %e3 = func.call @starts(%buf, %r2#1, %pa) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a4 = llvm.call @t_expect(%a3, %e3, %c4) : (i64, i1, i64) -> i64
    %lb = llvm.mlir.addressof @l_devbad : !llvm.ptr
    %r3:2 = func.call @t_sh_capture(%lb, %buf, %c512) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %failed = arith.cmpi ne, %r3#0, %c0 : i64
    %a5 = llvm.call @t_expect(%a4, %failed, %c5) : (i64, i1, i64) -> i64
    %mode = llvm.call @tcol_device_stat(%c0) : (i64) -> i64
    %a6 = llvm.call @t_expect_eq(%a5, %mode, %c0, %c10) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %bad = arith.cmpi ne, %a6, %c0 : i64
    scf.if %bad {
      %mf = llvm.mlir.addressof @m_shfail : !llvm.ptr
      llvm.call @stt_say(%mf, %a6) : (!llvm.ptr, i64) -> ()
    }
    return %a6 : i64
  }

  // The expected bitmap word i of a block of n values whose positions all
  // match (all) or none do.
  func.func private @vkc_word(%n: i64, %i: i64, %all: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %full = arith.constant 4294967295 : i64
    %lo = arith.muli %i, %c32 : i64
    %left = arith.subi %n, %lo : i64
    %none = arith.cmpi sle, %left, %c0 : i64
    %whole = arith.cmpi sge, %left, %c32 : i64
    %lc0 = arith.maxsi %left, %c0 : i64
    %lc = arith.minsi %lc0, %c32 : i64
    %sh = arith.shli %c1, %lc : i64
    %part = arith.subi %sh, %c1 : i64
    %w0 = arith.select %whole, %full, %part : i64
    %w1 = arith.select %none, %c0, %w0 : i64
    %w = arith.select %all, %w1, %c0 : i64
    return %w : i64
  }

  // One worker of test_venus_vkc_concurrent (header): arg = {context,
  // task t, rounds}; runs `rounds` runs and returns 0 or the first
  // failing check's code (1 begin, 2 stage, 3 run, 4 bitmap, 5 sum).
  func.func private @vkc_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c37 = arith.constant 37 : i64
    %c120 = arith.constant 120 : i64
    %c251 = arith.constant 251 : i64
    %c255 = arith.constant 255 : i64
    %c1024 = arith.constant 1024 : i64
    %fl = llvm.mlir.addressof @vkc_flight : !llvm.ptr
    %mx = llvm.mlir.addressof @vkc_maxflight : !llvm.ptr
    %ctx = llvm.load %arg : !llvm.ptr -> !llvm.ptr
    %tp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %rp = llvm.getelementptr %arg[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %t = llvm.load %tp : !llvm.ptr -> i64
    %rounds = llvm.load %rp : !llvm.ptr -> i64
    %buf = llvm.call @alloc(%c1024) : (i64) -> !llvm.ptr
    %err = scf.for %round = %c0 to %rounds step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %live = arith.cmpi eq, %acc, %c0 : i64
      %e = scf.if %live -> (i64) {
        %pa = arith.muli %t, %c37 : i64
        %pb = arith.muli %round, %c11 : i64
        %pc = arith.addi %pa, %pb : i64
        %pd = arith.remui %pc, %c251 : i64
        %p = arith.addi %pd, %c1 : i64
        %p8 = arith.trunci %p : i64 to i8
        %ms = llvm.call @memset(%buf, %p8, %c1024) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %k = llvm.call @vkc_begin(%ctx) : (!llvm.ptr) -> i64
        %began = arith.cmpi sge, %k, %c0 : i64
        %r = scf.if %began -> (i64) {
          %p1 = arith.addi %p, %c1 : i64
          %se = scf.for %j = %c0 to %c8 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
            %dj = arith.muli %j, %c120 : i64
            %n = arith.subi %c1024, %dj : i64
            %odd0 = arith.andi %j, %c1 : i64
            %odd = arith.cmpi ne, %odd0, %c0 : i64
            %clo = arith.select %odd, %p1, %p : i64
            %chi = arith.select %odd, %c255, %p : i64
            %b = llvm.call @vkc_stage(%ctx, %k, %buf, %c8, %n, %clo, %chi) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
            %a1 = llvm.call @t_expect_eq(%a, %b, %j, %c2) : (i64, i64, i64, i64) -> i64
            scf.yield %a1 : i64
          }
          %staged = arith.cmpi eq, %se, %c0 : i64
          %q = scf.if %staged -> (i64) {
            %f0 = llvm.atomicrmw add %fl, %c1 acq_rel : !llvm.ptr, i64
            %f1 = arith.addi %f0, %c1 : i64
            %m0 = llvm.atomicrmw max %mx, %f1 acq_rel : !llvm.ptr, i64
            %rr = llvm.call @vkc_run(%ctx, %k, %c2) : (!llvm.ptr, i64, i64) -> i64
            %f2 = llvm.atomicrmw sub %fl, %c1 acq_rel : !llvm.ptr, i64
            %a3 = llvm.call @t_expect_eq(%c0, %rr, %c0, %c3) : (i64, i64, i64, i64) -> i64
            %ran = arith.cmpi eq, %a3, %c0 : i64
            %chk = scf.if %ran -> (i64) {
              %results = llvm.call @vkc_result(%ctx, %k) : (!llvm.ptr, i64) -> !llvm.ptr
              %c17 = arith.constant 17 : i64
              %cb = scf.for %j = %c0 to %c8 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
                %dj = arith.muli %j, %c120 : i64
                %n = arith.subi %c1024, %dj : i64
                %odd0 = arith.andi %j, %c1 : i64
                %even = arith.cmpi eq, %odd0, %c0 : i64
                %offset = arith.muli %j, %c17 : i64
                %res = func.call @at(%results, %offset) : (!llvm.ptr, i64) -> !llvm.ptr
                %wb = scf.for %i = %c0 to %c32 step %c1 iter_args(%ok = %a) -> (i64) : i64 {
                  %wp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                  %w32 = llvm.load %wp : !llvm.ptr -> i32
                  %w = arith.extui %w32 : i32 to i64
                  %want = func.call @vkc_word(%n, %i, %even) : (i64, i64, i1) -> i64
                  %o1 = llvm.call @t_expect_eq(%ok, %w, %want, %c4) : (i64, i64, i64, i64) -> i64
                  scf.yield %o1 : i64
                }
                %sp = llvm.getelementptr %res[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                %sum = llvm.load %sp : !llvm.ptr -> i64
                %np = arith.muli %n, %p : i64
                %a2 = llvm.call @t_expect_eq(%wb, %sum, %np, %c5) : (i64, i64, i64, i64) -> i64
                scf.yield %a2 : i64
              }
              scf.yield %cb : i64
            } else {
              scf.yield %a3 : i64
            }
            scf.yield %chk : i64
          } else {
            scf.yield %se : i64
          }
          llvm.call @vkc_end(%ctx, %k) : (!llvm.ptr, i64) -> ()
          scf.yield %q : i64
        } else {
          scf.yield %c1 : i64
        }
        scf.yield %r : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %e : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %err : i64
  }

  func.func @test_venus_vkc_concurrent() -> i64 attributes {test.cases = "gpu-venus", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c48 = arith.constant 48 : i64
    %c1000 = arith.constant 1000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @m_novenus : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %ctx = llvm.call @vkc_get() : () -> !llvm.ptr
    %hc = llvm.icmp "ne" %ctx, %null : !llvm.ptr
    %a0 = llvm.call @t_expect(%c0, %hc, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %hc, ^runs, ^out(%a0 : i64)
  ^runs:
    // The 48 runs from this task, one after another.
    %one = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %ctx, %one : !llvm.ptr, !llvm.ptr
    %o1 = llvm.getelementptr %one[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %one[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %o1 : i64, !llvm.ptr
    llvm.store %c48, %o2 : i64, !llvm.ptr
    %s0 = llvm.call @monotonic_ns() : () -> i64
    %es = func.call @vkc_worker(%one) : (!llvm.ptr) -> i64
    %s1 = llvm.call @monotonic_ns() : () -> i64
    %a1 = llvm.call @t_expect_eq(%a0, %es, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // Then eight tasks of six runs each at once.
    %fl = llvm.mlir.addressof @vkc_flight : !llvm.ptr
    %mx = llvm.mlir.addressof @vkc_maxflight : !llvm.ptr
    llvm.store %c0, %mx atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %ab = arith.muli %c8, %c24 : i64
    %args = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %tb = arith.muli %c8, %c8 : i64
    %tasks = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %spawned = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %a1) -> (i64) : i64 {
      %ao = arith.muli %i, %c3 : i64
      %ap = llvm.getelementptr %args[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %ctx, %ap : !llvm.ptr, !llvm.ptr
      %tp = llvm.getelementptr %ap[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %rp = llvm.getelementptr %ap[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %ti = arith.addi %i, %c1 : i64
      llvm.store %ti, %tp : i64, !llvm.ptr
      llvm.store %c6, %rp : i64, !llvm.ptr
      %tk = work.spawn @vkc_worker(%ap) io
      %kp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %tk, %kp : !llvm.ptr, !llvm.ptr
      %ok = llvm.icmp "ne" %tk, %null : !llvm.ptr
      %a = llvm.call @t_expect(%acc, %ok, %c3) : (i64, i1, i64) -> i64
      scf.yield %a : i64
    }
    %joined = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %spawned) -> (i64) : i64 {
      %kp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %tk = llvm.load %kp : !llvm.ptr -> !llvm.ptr
      %live = llvm.icmp "ne" %tk, %null : !llvm.ptr
      %j = scf.if %live -> (i64) {
        %x = work.join %tk
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      // Worker i's failing check k shows as 10 (i + 1) + k.
      %ti = arith.addi %i, %c1 : i64
      %base = arith.muli %ti, %c10 : i64
      %code = arith.addi %base, %j : i64
      %clean = arith.cmpi eq, %j, %c0 : i64
      %a = llvm.call @t_expect(%acc, %clean, %code) : (i64, i1, i64) -> i64
      scf.yield %a : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    llvm.call @free(%args) : (!llvm.ptr) -> ()
    llvm.call @free(%tasks) : (!llvm.ptr) -> ()
    %idle = llvm.load %fl atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %drained = arith.cmpi eq, %idle, %c0 : i64
    %a2 = llvm.call @t_expect(%joined, %drained, %c20) : (i64, i1, i64) -> i64
    %m = llvm.load %mx atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %ds = arith.subi %s1, %s0 : i64
    %dc = arith.subi %t1, %t0 : i64
    %us = arith.divui %ds, %c1000 : i64
    %uc = arith.divui %dc, %c1000 : i64
    %mb = llvm.mlir.addressof @m_vbench : !llvm.ptr
    %msr = llvm.mlir.addressof @m_vserial : !llvm.ptr
    %mcc = llvm.mlir.addressof @m_vconc : !llvm.ptr
    %mfl = llvm.mlir.addressof @m_vflight : !llvm.ptr
    %mnl = llvm.mlir.addressof @m_vnl : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%c48) : (i64) -> ()
    llvm.call @puts(%msr) : (!llvm.ptr) -> ()
    llvm.call @putu64(%us) : (i64) -> ()
    llvm.call @puts(%mcc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%uc) : (i64) -> ()
    llvm.call @puts(%mfl) : (!llvm.ptr) -> ()
    llvm.call @putu64(%m) : (i64) -> ()
    llvm.call @puts(%mnl) : (!llvm.ptr) -> ()
    llvm.call @vkc_put(%ctx) : (!llvm.ptr) -> ()
    cf.br ^out(%a2 : i64)
  ^out(%r: i64):
    return %r : i64
  }
}
