// Write-path codec choice (spec §14.2, §29.5, §41.5): a per-shard cost
// model chooses raw, LZ4 (level 1), LZ4 hash chains (level 9) or
// Zstandard level 3 for each chunk, minimising the expected time a chunk
// of B logical bytes costs over its life:
//   raw:     B (w + R d_r)
//   codec c: B (e_c + R x_c) + r_c B (w + R d_r)
// for device write and read time w, d_r per byte, encode CPU time e_c and
// decode CPU time x_c per logical byte, compression ratio r_c (stored /
// logical) and R = @CODEC_READS expected decodes per write (the chunk
// cache absorbs repeated reads; the write itself and one later miss).
// The device time saved, B (1 - r_c)(w + R d_r), is weighed against the
// CPU it costs, as the spec's B(1-r)/W comparison; when every codec costs
// more CPU than it saves device time (a fast device, a slow CPU or
// saturated CPUs inflating the measured encode time), the chunk is stored
// raw without a compression attempt.  This is the decision rule of
// cost-based adaptive compression (Krintz and Sucu, "Adaptive On-the-Fly
// Compression", IEEE TPDS 17(1), 2006; Wiseman et al., "Self-Adaptive
// Compression", and the per-block selection of Btrfs/ZFS-style
// heuristics), with every input measured on the running system:
//   * r_c, e_c: exponentially weighted moving averages (weight 1/8) per
//     shard and option of each encode's ratio (1 when the result is not
//     kept, i.e. above 9/10) and CPU time (the task's own runtime,
//     sched_task_runtime, so preemption and interrupts do not count);
//   * x_c: EWMA per codec of decode CPU time (extent_decode reports every
//     decode through st_codec_note_decode); before the first decode the
//     reference decoders' published speeds (@CODEC_DEC_LZ4,
//     @CODEC_DEC_ZSTD ns per KiB);
//   * w, d_r: EWMA per store of the device's service time per byte of
//     synchronous segment writes and reads (st_dev_io reports through
//     st_dev_note), @CODEC_DEV_PRIOR before the first; store_set_codec_dev
//     fixes both (shell `obj codec`), 0 returns to measuring.
// Exploration: an option with fewer than 2 samples is tried first, and
// every @CODEC_PROBE-th chunk of a shard tries the options in turn
// whatever the model says, so estimates follow changing data (an
// epsilon-greedy bandit with a deterministic schedule).  Data that already
// looks compressed or encrypted (extent_incompressible) is stored raw
// without an attempt and without touching the estimates.
// The model is per shard (@shard::@codec, @codec_model in
// guest/layout/store.mlir); updates are lock-free atomic loads and stores,
// so concurrent writers may lose an update, which only shifts an average.
//
//   st_codec_encode(sh, src, len, dst, cout) -> stored bytes in dst (>= len
//       bytes; the codec id in *cout)
//   st_codec_note_decode(codec, llen, ns)   extent_decode's measurement
//   st_dev_note(st, op, len, ns)            st_dev_io's measurement
//   st_cpu_ns() -> CPU ns of the running task (0 outside a task)
//   st_codec_stat(st, k) -> sum over shards: k 0..3 chunks stored per
//       option (@COPT_*), 4 chunks the cost model stored raw, 5 probes,
//       6 write-path encode CPU ns; 7 the device write ns per KiB in use;
//       8 CPU ns charged to the maintenance job; 9 chunks prepared by
//       parallel chunk tasks (store/object.mlir prepare_all); 10 the
//       device read ns per KiB in use (store/tcoltab.mlir's cost model)
//   store_set_codec_dev(st, ns_per_kib)     fixed device cost; 0 measure
//
// CPU accounting (spec 5.1, 32.1): compression for a writer runs in the
// writer's task or in chunk tasks it spawns, which inherit its job
// (sched/job.mlir), so sched_charge bills the writer's job for every encode
// wherever it runs.  The store's own background work - cleaning and cold
// recompression - is billed to a maintenance job created with the volume
// (@store::@mjob): the maintenance task works for it, and every cleaner
// pass, including one a writer runs in the foreground because segments ran
// out, switches the calling task to it for the pass (st_maint_enter /
// st_maint_exit) so its children inherit it too.
//   st_maint_init(st), st_maint_free(st)    volume creation / destruction
//   st_maint_enter(st) -> previous job (a reference the caller keeps)
//   st_maint_exit(st, prev)                 back to prev, reference dropped
//
// Cold dictionary choice (spec §14.2 [D22]: group cold data by
// similarity, as RubikFS clusters similar read-only data before
// compressing it): the cleaner's Zstandard recompression uses, of the
// volume's dictionaries (store/dict.mlir), the one whose similarity sketch
// (lib/compress/sketch.mlir: min-hash features of content-defined
// anchors, Shilane et al., FAST 2012) shares the most features with the
// chunk's, so chunks of one data family share the dictionary trained on
// that family even after a newer dictionary became current; no shared
// feature keeps the current dictionary.  Dictionary sketches are computed
// once per id and cached in @store::@dsk.
//   st_dict_pick(st, src, len, cur) -> dictionary id in 1..cur (store_stat
//       36 counts picks other than cur)
//   st_dict_sketch_free(st)                 volume destruction
// Complexity: O(1) per decision; the encode is the codec's; a dictionary
// pick O(len + ids x @SK_FEATURES), each dictionary's sketch O(its size)
// once.
module {
  // Decode CPU ns per KiB per codec id (raw, LZ4, Zstandard), EWMA; 0
  // before the first sample.
  llvm.mlir.global internal @dec_ns(dense<0> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>

  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_task_runtime(!llvm.ptr) -> i64
  llvm.func @extent_encode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @extent_incompressible(!llvm.ptr, i64) -> i1
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @sched_job_new() -> !llvm.ptr
  llvm.func @sched_job_get(!llvm.ptr)
  llvm.func @sched_job_put(!llvm.ptr)
  llvm.func @sched_job_switch(!llvm.ptr) -> !llvm.ptr
  llvm.func @sched_job_stat(!llvm.ptr, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @st_dict_get(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @sk_compute(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @sk_match(!llvm.ptr, !llvm.ptr) -> i64

  // ---- maintenance job ------------------------------------------------------
  func.func @st_maint_init(%s: !llvm.ptr) {
    %j = llvm.call @sched_job_new() : () -> !llvm.ptr
    layout.store %j, %s, @store::@mjob : !llvm.ptr, !llvm.ptr
    return
  }
  func.func @st_maint_free(%s: !llvm.ptr) {
    %j = layout.load %s, @store::@mjob : !llvm.ptr -> !llvm.ptr
    llvm.call @sched_job_put(%j) : (!llvm.ptr) -> ()
    return
  }
  // Switches the running task to the maintenance job (none made: no
  // switch); returns the job it worked for, with a reference the caller
  // passes to st_maint_exit.
  func.func @st_maint_enter(%s: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %j = layout.load %s, @store::@mjob : !llvm.ptr -> !llvm.ptr
    %t = llvm.call @sched_current() : () -> !llvm.ptr
    %hasj = llvm.icmp "ne" %j, %z : !llvm.ptr
    %hast = llvm.icmp "ne" %t, %z : !llvm.ptr
    %go = arith.andi %hasj, %hast : i1
    %r = scf.if %go -> (!llvm.ptr) {
      // The switch drops the task's reference to its job; ours keeps it.
      %cur = layout.load %t, @task::@group : !llvm.ptr -> !llvm.ptr
      llvm.call @sched_job_get(%cur) : (!llvm.ptr) -> ()
      %prev = llvm.call @sched_job_switch(%j) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %prev : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  func.func @st_maint_exit(%s: !llvm.ptr, %prev: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %j = layout.load %s, @store::@mjob : !llvm.ptr -> !llvm.ptr
    %t = llvm.call @sched_current() : () -> !llvm.ptr
    %hasj = llvm.icmp "ne" %j, %z : !llvm.ptr
    %hast = llvm.icmp "ne" %t, %z : !llvm.ptr
    %go = arith.andi %hasj, %hast : i1
    scf.if %go {
      %o = llvm.call @sched_job_switch(%prev) : (!llvm.ptr) -> !llvm.ptr
      llvm.call @sched_job_put(%prev) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @st_cpu_ns() -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = llvm.call @sched_current() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %v = llvm.call @sched_task_runtime(%t) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // *p += (x - *p) / 8, or *p = x while it is 0 (no sample yet); x >= 1.
  func.func private @ewma(%p: !llvm.ptr, %x0: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %x = arith.maxsi %x0, %c1 : i64
    %old = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %first = arith.cmpi eq, %old, %c0 : i64
    %d = arith.subi %x, %old : i64
    %q = arith.divsi %d, %c8 : i64
    %upd = arith.addi %old, %q : i64
    %nv = arith.select %first, %x, %upd : i64
    llvm.store %nv, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func private @bump(%p: !llvm.ptr, %d: i64) {
    %o = llvm.atomicrmw add %p, %d monotonic : !llvm.ptr, i64
    return
  }

  // ns * 1024 / bytes (per KiB), bytes > 0.
  func.func private @per_kib(%ns: i64, %bytes: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %x = arith.shli %ns, %c10 : i64
    %r = arith.divui %x, %bytes : i64
    return %r : i64
  }

  func.func @st_codec_note_decode(%codec: i64, %llen: i64, %ns: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %known = arith.cmpi ule, %codec, %c2 : i64
    %some = arith.cmpi ugt, %llen, %c0 : i64
    %ok = arith.andi %known, %some : i1
    scf.if %ok {
      %g = llvm.mlir.addressof @dec_ns : !llvm.ptr
      %p = llvm.getelementptr %g[%codec] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = func.call @per_kib(%ns, %llen) : (i64, i64) -> i64
      func.call @ewma(%p, %v) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @st_dev_note(%s: !llvm.ptr, %op: i64, %len: i64, %ns: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %some = arith.cmpi ugt, %len, %c0 : i64
    scf.if %some {
      %v = func.call @per_kib(%ns, %len) : (i64, i64) -> i64
      %isw = arith.cmpi eq, %op, %c1 : i64
      %wp = layout.addr %s, @store::@dev_wns : !llvm.ptr
      %rp = layout.addr %s, @store::@dev_rns : !llvm.ptr
      %p = llvm.select %isw, %wp, %rp : i1, !llvm.ptr
      func.call @ewma(%p, %v) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @store_set_codec_dev(%s: !llvm.ptr, %v: i64) {
    layout.store %v, %s, @store::@dev_fixed atomic release : i64, !llvm.ptr
    return
  }

  // Device (write, read) ns per KiB in use.
  func.func private @dev_cost(%s: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %prior = layout.constant @CODEC_DEV_PRIOR
    %fx = layout.load %s, @store::@dev_fixed atomic acquire : !llvm.ptr -> i64
    %w0 = layout.load %s, @store::@dev_wns atomic monotonic : !llvm.ptr -> i64
    %r0 = layout.load %s, @store::@dev_rns atomic monotonic : !llvm.ptr -> i64
    %nw = arith.cmpi eq, %w0, %c0 : i64
    %nr = arith.cmpi eq, %r0, %c0 : i64
    %w1 = arith.select %nw, %prior, %w0 : i64
    %r1 = arith.select %nr, %prior, %r0 : i64
    %fixed = arith.cmpi ne, %fx, %c0 : i64
    %w = arith.select %fixed, %fx, %w1 : i64
    %r = arith.select %fixed, %fx, %r1 : i64
    return %w, %r : i64, i64
  }

  // Decode ns per KiB of codec id cid (measured, else the prior).
  func.func private @dec_cost(%cid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %g = llvm.mlir.addressof @dec_ns : !llvm.ptr
    %p = llvm.getelementptr %g[%cid] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %pl = layout.constant @CODEC_DEC_LZ4
    %pz = layout.constant @CODEC_DEC_ZSTD
    %isz = arith.cmpi eq, %cid, %c2 : i64
    %prior = arith.select %isz, %pz, %pl : i64
    %none = arith.cmpi eq, %v, %c0 : i64
    %r = arith.select %none, %prior, %v : i64
    return %r : i64
  }

  // Codec id an option produces when its result is kept.
  func.func private @opt_codec(%o: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %kz = layout.constant @COPT_ZSTD
    %isz = arith.cmpi eq, %o, %kz : i64
    %r = arith.select %isz, %c2, %c1 : i64
    return %r : i64
  }

  // (option, probe) for the next chunk of shard sh.
  func.func private @choose(%sh: !llvm.ptr) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %true = arith.constant true
    %false = arith.constant false
    %nopt = layout.constant @COPTS
    %period = layout.constant @CODEC_PROBE
    %reads = layout.constant @CODEC_READS
    %m = layout.addr %sh, @shard::@codec : !llvm.ptr
    %kp = layout.addr %m, @codec_model::@chunks : !llvm.ptr
    %k = llvm.atomicrmw add %kp, %c1 monotonic : !llvm.ptr, i64
    // An option still short of two samples.
    %ex = scf.for %o = %c1 to %nopt step %c1 iter_args(%f = %c0) -> (i64) : i64 {
      %np = layout.addr %m, @codec_model::@n[%o] : !llvm.ptr
      %n = llvm.load %np atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %few = arith.cmpi ult, %n, %c2 : i64
      %none = arith.cmpi eq, %f, %c0 : i64
      %take = arith.andi %few, %none : i1
      %f2 = arith.select %take, %o, %f : i64
      scf.yield %f2 : i64
    }
    %explore = arith.cmpi ne, %ex, %c0 : i64
    %ph = arith.remui %k, %period : i64
    %pm1 = arith.subi %period, %c1 : i64
    %due = arith.cmpi eq, %ph, %pm1 : i64
    %round = arith.divui %k, %period : i64
    %nc = arith.subi %nopt, %c1 : i64
    %ri = arith.remui %round, %nc : i64
    %po = arith.addi %ri, %c1 : i64
    %r:2 = scf.if %explore -> (i64, i1) {
      scf.yield %ex, %true : i64, i1
    } else {
      %q:2 = scf.if %due -> (i64, i1) {
        scf.yield %po, %true : i64, i1
      } else {
        %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
        %dev:2 = func.call @dev_cost(%s) : (!llvm.ptr) -> (i64, i64)
        %rd = arith.muli %reads, %dev#1 : i64
        %craw = arith.addi %dev#0, %rd : i64
        %best:2 = scf.for %o = %c1 to %nopt step %c1 iter_args(%bo = %c0, %bc = %craw) -> (i64, i64) : i64 {
          %ep = layout.addr %m, @codec_model::@enc[%o] : !llvm.ptr
          %e = llvm.load %ep atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          %rp = layout.addr %m, @codec_model::@ratio[%o] : !llvm.ptr
          %ratio = llvm.load %rp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          %cid = func.call @opt_codec(%o) : (i64) -> i64
          %x = func.call @dec_cost(%cid) : (i64) -> i64
          %rx = arith.muli %reads, %x : i64
          %cpu = arith.addi %e, %rx : i64
          %io0 = arith.muli %ratio, %craw : i64
          %io = arith.shrui %io0, %c16 : i64
          %cost = arith.addi %cpu, %io : i64
          %better = arith.cmpi ult, %cost, %bc : i64
          %no = arith.select %better, %o, %bo : i64
          %nc2 = arith.select %better, %cost, %bc : i64
          scf.yield %no, %nc2 : i64, i64
        }
        scf.yield %best#0, %false : i64, i1
      }
      scf.yield %q#0, %q#1 : i64, i1
    }
    return %r#0, %r#1 : i64, i1
  }

  // Stores src raw in dst: the chunk counts as raw without an attempt.
  func.func private @store_raw(%sh: !llvm.ptr, %src: !llvm.ptr, %len: i64, %dst: !llvm.ptr, %cout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %u = llvm.call @memcpy(%dst, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %c0, %cout : i64, !llvm.ptr
    %ki = layout.constant @SHST_RAWSKIP
    %sa = layout.addr %sh, @shard::@stats[%ki] : !llvm.ptr
    func.call @bump(%sa, %c1) : (!llvm.ptr, i64) -> ()
    %m = layout.addr %sh, @shard::@codec : !llvm.ptr
    %kr = layout.constant @COPT_RAW
    %cp = layout.addr %m, @codec_model::@chosen[%kr] : !llvm.ptr
    func.call @bump(%cp, %c1) : (!llvm.ptr, i64) -> ()
    return %len : i64
  }

  func.func @st_codec_encode(%sh: !llvm.ptr, %src: !llvm.ptr, %len: i64, %dst: !llvm.ptr, %cout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %m = layout.addr %sh, @shard::@codec : !llvm.ptr
    %skip = llvm.call @extent_incompressible(%src, %len) : (!llvm.ptr, i64) -> i1
    %r = scf.if %skip -> (i64) {
      %x = func.call @store_raw(%sh, %src, %len, %dst, %cout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %ch:2 = func.call @choose(%sh) : (!llvm.ptr) -> (i64, i1)
      %raw = arith.cmpi eq, %ch#0, %c0 : i64
      %y = scf.if %raw -> (i64) {
        %sp = layout.addr %m, @codec_model::@cpu_skip : !llvm.ptr
        func.call @bump(%sp, %c1) : (!llvm.ptr, i64) -> ()
        %x = func.call @store_raw(%sh, %src, %len, %dst, %cout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %t0 = func.call @st_cpu_ns() : () -> i64
        %n = llvm.call @extent_encode(%src, %len, %ch#0, %dst, %cout) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %t1 = func.call @st_cpu_ns() : () -> i64
        %ns = arith.subi %t1, %t0 : i64
        %codec = llvm.load %cout : !llvm.ptr -> i64
        %kept = arith.cmpi ne, %codec, %c0 : i64
        %one = arith.constant 65536 : i64
        %n16 = arith.shli %n, %c16 : i64
        %rk = arith.divui %n16, %len : i64
        %ratio = arith.select %kept, %rk, %one : i64
        %rp = layout.addr %m, @codec_model::@ratio[%ch#0] : !llvm.ptr
        func.call @ewma(%rp, %ratio) : (!llvm.ptr, i64) -> ()
        %e = func.call @per_kib(%ns, %len) : (i64, i64) -> i64
        %ep = layout.addr %m, @codec_model::@enc[%ch#0] : !llvm.ptr
        func.call @ewma(%ep, %e) : (!llvm.ptr, i64) -> ()
        %np = layout.addr %m, @codec_model::@n[%ch#0] : !llvm.ptr
        func.call @bump(%np, %c1) : (!llvm.ptr, i64) -> ()
        %tp = layout.addr %m, @codec_model::@enc_ns : !llvm.ptr
        func.call @bump(%tp, %ns) : (!llvm.ptr, i64) -> ()
        scf.if %ch#1 {
          %pp = layout.addr %m, @codec_model::@probes : !llvm.ptr
          func.call @bump(%pp, %c1) : (!llvm.ptr, i64) -> ()
        }
        %slot = arith.select %kept, %ch#0, %c0 : i64
        %cp = layout.addr %m, @codec_model::@chosen[%slot] : !llvm.ptr
        func.call @bump(%cp, %c1) : (!llvm.ptr, i64) -> ()
        scf.yield %n : i64
      }
      scf.yield %y : i64
    }
    return %r : i64
  }

  // Sum over the shards of model field k (0..6 and 9, see st_codec_stat).
  func.func private @shard_sum(%s: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %sum = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %m = layout.addr %sh, @shard::@codec : !llvm.ptr
      %ki = arith.index_cast %k : i64 to index
      %pp = scf.index_switch %ki -> !llvm.ptr
      case 4 {
        %p = layout.addr %m, @codec_model::@cpu_skip : !llvm.ptr
        scf.yield %p : !llvm.ptr
      }
      case 5 {
        %p = layout.addr %m, @codec_model::@probes : !llvm.ptr
        scf.yield %p : !llvm.ptr
      }
      case 6 {
        %p = layout.addr %m, @codec_model::@enc_ns : !llvm.ptr
        scf.yield %p : !llvm.ptr
      }
      case 9 {
        %p = layout.addr %m, @codec_model::@helped : !llvm.ptr
        scf.yield %p : !llvm.ptr
      }
      default {
        %p = layout.addr %m, @codec_model::@chosen[%k] : !llvm.ptr
        scf.yield %p : !llvm.ptr
      }
      %v = llvm.load %pp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %a2 = arith.addi %a, %v : i64
      scf.yield %a2 : i64
    }
    return %sum : i64
  }

  func.func @st_codec_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 7 {
      %d:2 = func.call @dev_cost(%s) : (!llvm.ptr) -> (i64, i64)
      scf.yield %d#0 : i64
    }
    case 8 {
      %j = layout.load %s, @store::@mjob : !llvm.ptr -> !llvm.ptr
      %v = llvm.call @sched_job_stat(%j, %c0) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 10 {
      %d:2 = func.call @dev_cost(%s) : (!llvm.ptr) -> (i64, i64)
      scf.yield %d#1 : i64
    }
    default {
      %v = func.call @shard_sum(%s, %k) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  // ---- cold dictionary choice (spec §14.2 [D22]) ------------------------------
  // Dictionary sketches: (@DICT_MAX + 1) entries of {state, @SK_FEATURES
  // features} indexed by id, allocated on first use (@store::@dsk); state 0
  // not computed, 2 being computed (by one task, claimed with a
  // compare-exchange), 1 ready.
  func.func private @dsk_table(%s: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t0 = layout.load %s, @store::@dsk atomic acquire : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %t0, %null : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      %km = layout.constant @DICT_MAX
      %nf = layout.constant @SK_FEATURES
      %n = arith.addi %km, %c1 : i64
      %w = arith.addi %nf, %c1 : i64
      %ew = arith.muli %n, %w : i64
      %b = arith.muli %ew, %c8 : i64
      %t = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
      %slot = layout.addr %s, @store::@dsk : !llvm.ptr
      %res = llvm.cmpxchg %slot, %null, %t acq_rel acquire : !llvm.ptr, !llvm.ptr
      %won = llvm.extractvalue %res[1] : !llvm.struct<(ptr, i1)>
      %cur = llvm.extractvalue %res[0] : !llvm.struct<(ptr, i1)>
      %x = scf.if %won -> (!llvm.ptr) {
        scf.yield %t : !llvm.ptr
      } else {
        llvm.call @free(%t) : (!llvm.ptr) -> ()
        scf.yield %cur : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %t0 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // The features of dictionary id, or null (no table, no such dictionary,
  // or another task is computing them).
  func.func private @dsk_get(%s: !llvm.ptr, %id: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = func.call @dsk_table(%s) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %null : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %nf = layout.constant @SK_FEATURES
      %w = arith.addi %nf, %c1 : i64
      %o = arith.muli %id, %w : i64
      %e = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %f = llvm.getelementptr %e[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %st = llvm.load %e atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %ready = arith.cmpi eq, %st, %c1 : i64
      %x = scf.if %ready -> (!llvm.ptr) {
        scf.yield %f : !llvm.ptr
      } else {
        %res = llvm.cmpxchg %e, %c0, %c2 acq_rel monotonic : !llvm.ptr, i64
        %mine = llvm.extractvalue %res[1] : !llvm.struct<(i64, i1)>
        %y = scf.if %mine -> (!llvm.ptr) {
          %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          llvm.store %c0, %lp : i64, !llvm.ptr
          %d = llvm.call @st_dict_get(%s, %id, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
          %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
          %z = scf.if %nod -> (!llvm.ptr) {
            llvm.store %c0, %e atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            scf.yield %null : !llvm.ptr
          } else {
            %dl = llvm.load %lp : !llvm.ptr -> i64
            llvm.call @sk_compute(%d, %dl, %f) : (!llvm.ptr, i64, !llvm.ptr) -> ()
            llvm.store %c1, %e atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            scf.yield %f : !llvm.ptr
          }
          scf.yield %z : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        scf.yield %y : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @st_dict_pick(%s: !llvm.ptr, %src: !llvm.ptr, %len: i64, %cur: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nf = layout.constant @SK_FEATURES
    %sk = llvm.alloca %nf x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @sk_compute(%src, %len, %sk) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %top = arith.addi %cur, %c1 : i64
    // Ascending ids with >=: the newest of equally similar dictionaries.
    %best:2 = scf.for %id = %c1 to %top step %c1 iter_args(%bi = %cur, %bm = %c0) -> (i64, i64) : i64 {
      %f = func.call @dsk_get(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      %has = llvm.icmp "ne" %f, %null : !llvm.ptr
      %m = scf.if %has -> (i64) {
        %x = llvm.call @sk_match(%sk, %f) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %some = arith.cmpi ugt, %m, %c0 : i64
      %ge = arith.cmpi uge, %m, %bm : i64
      %take = arith.andi %some, %ge : i1
      %ni = arith.select %take, %id, %bi : i64
      %nm = arith.select %take, %m, %bm : i64
      scf.yield %ni, %nm : i64, i64
    }
    %other = arith.cmpi ne, %best#0, %cur : i64
    scf.if %other {
      %p = layout.addr %s, @store::@dict_sim : !llvm.ptr
      func.call @bump(%p, %c1) : (!llvm.ptr, i64) -> ()
    }
    return %best#0 : i64
  }

  func.func @st_dict_sketch_free(%s: !llvm.ptr) {
    %t = layout.load %s, @store::@dsk : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return
  }
}
