// Trace rings and sampled latency records (spec 22.4): inexpensive,
// opt-in observability, off unless the shell's `trace on` enables it.
//
// Enable mask.  Event kind k (guest/layout/trace.mlir: irq, exc, panic,
// switch, wake, virtio, timer, the three sampled latencies and stack
// samples) is bit k of @trace_mask; trace_on(kind) is one relaxed load and a bit test, so a
// disabled hook costs a load and a not-taken branch once whole-program
// inlining has put it at the call site.
//
// Rings.  Each CPU owns a @trace_cpu (allocated for every CPU the first
// time a mask is set, never freed): a ring of TRACE_RING fixed 32-byte
// records {tsc, seq, kind, a, b} written only by that CPU with interrupts
// saved, so a write is O(1) and needs no lock or atomic read-modify-write.
// Each record is its own seqlock (Boehm, "Can seqlocks get along with
// programming language memory models?", MSPC 2012): the writer of record
// h stores ~h (busy) into the slot's seq, a release fence, the fields
// (relaxed), then h (release), then the head h + 1 (release).  Readers on
// any CPU (the shell, the panic report) take a record in the window of
// the head, load its seq (acquire), copy the fields (relaxed), an acquire
// fence and the seq again: equal to the record's number both times, or
// the copy is discarded (lapped, or being overwritten: any field the copy
// read from the overwriting writer comes after its busy store, so the
// second read sees busy or later).  The whole ring of TRACE_RING records
// stays readable.  The layout follows the Linux ftrace per-CPU ring idea
// (kernel/trace/ring_buffer.c) reduced to fixed-size overwrite-oldest
// records; the latency ring of the last samples works the same way.
//
// Sampled latencies.  1 in N (trace_set_period, default
// TRACE_LAT_PERIOD = 64) operations of an enabled latency kind on a CPU is
// measured in TSC cycles: interrupt entry to handler exit (core/idt.mlir),
// wake-up to switch-in (sched/task.mlir) and virtio submit to completion
// (io/virtio.mlir).  Operations that start and end on different CPUs carry
// their start through @trace_pend, a table of TRACE_PEND {key, tsc} slots
// indexed by a Fibonacci hash of the key (the task, or the queue and
// descriptor head): the start claims its slot with a CAS (an occupied slot
// is taken over only when its start is over a second old), the end
// releases it with a CAS, so a collision loses one sample and never
// misattributes one.  A sample goes into its CPU's DDSketch for the kind
// (lib/sketch/ddsketch.mlir, Masson, Rim, Lee, PVLDB 2019: relative error
// alpha = 1% + 1e-8, exact count and maximum; @trace_cpu::@lat) and into
// the CPU's ring of the last TRACE_LAT_LAST samples.  trace_lat_quantile
// merges the sketches of every CPU (merging adds bucket counts, so the
// result is the sketch of all samples) into a scratch sketch and queries
// it, O(MAX_CPUS * DDS_BUCKETS).
//
// API (kinds and latency kinds: guest/layout/trace.mlir):
//   trace_on(kind) -> i1                    one load
//   trace_set_mask(mask) -> 0 | -ENOMEM     allocates the rings on first
//       use; newly enabled latency kinds start with empty statistics
//   trace_mask_get() -> mask
//   trace_set_period(n) -> 0 | -EINVAL      1-in-n sampling, n >= 1
//   trace_period_get() -> n
//   trace_event(kind, a, b)                 record on this CPU when enabled
//   trace_irq_enter(vec, rip) -> t0, trace_irq_exit(t0)    idt hooks
//   trace_switch(prev, next), trace_wake(t, blocked)       scheduler hooks
//   trace_vq_submit(q, head), trace_vq_complete(q, head, len)  virtio hooks
//   trace_timer(fn)                         timer callback about to run
//   trace_head(cpu) -> records ever written on cpu (0: no ring)
//   trace_rec_read(cpu, seq, out) -> i1     copy record seq into out
//       (@trace_rec); false once overwritten or not yet written
//   trace_kind_name(kind) -> NUL-terminated name ("?" when unknown)
//   trace_lat_record(lkind, cycles)         add a sample on this CPU
//   trace_lat_count(lkind) -> samples on every CPU
//   trace_lat_quantile(lkind, permille) -> cycles | -1 (no samples) |
//       -ENOMEM (no scratch sketch); within (1% + 1e-8) of the exact
//       quantile (plus 1/2 cycle), permille 1000 is the exact maximum
//   trace_lat_head(cpu), trace_lat_read(cpu, seq, out) -> i1
//       the CPU's last samples (@trace_lat_rec), like trace_head/rec_read
//   trace_sample(frame)                     timer tick (core/idt.mlir): a
//       stack sample of the interrupted context, O(TRACE_SAMPLE_DEPTH *
//       (page walk + 1)) (core/ksyms.mlir ksym_walk)
// Every operation is O(1) except where stated.
//
// Stack samples (kind sample).  While the kind is enabled every CPU's
// scheduler tick (core/idt.mlir r0_irq, vector 0xF0, 1 ms) records the
// interrupted rip and up to TRACE_SAMPLE_DEPTH return addresses of the
// interrupted frame-pointer chain: the time-based sampling of Linux perf's
// cpu-clock event with frame-pointer call chains (perf record -g,
// arch/x86/events/core.c perf_callchain_kernel), whose output folds into
// Gregg's flame graphs (tools/symbolize.py).  The walk is ksym_walk from
// the interrupted rbp (the stub's frame-pointer slot below @irq_frame), the
// same never-faulting walk the panic report uses.  A sample is one
// TRACE_SAMPLE record {rip, n} and ceil(n / 2) TRACE_STACK records with
// two return addresses each, pushed back to back in the interrupt handler
// (interrupts off), so a reader finds them at consecutive sequence numbers
// and drops a sample any of whose records was overwritten.  An interrupt
// in a function's prologue, before it pushed rbp, attributes that sample's
// stack to the caller's frame and misses the caller itself (the usual
// frame-pointer sampling blind spot).  Enabling the kind is a tick
// dependency (Linux TICK_DEP_BIT_PERF_EVENTS): a CPU running a task keeps
// its tick while sampling (sched/idle.mlir tick_wanted), and
// trace_set_mask pokes every other CPU (sched_poke_all) and restarts its
// own tick (sched_tick_restart) so a tick-stopped one re-evaluates; idle
// CPUs stay tickless and take no samples.
module {
  llvm.mlir.global internal @trace_mask(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @trace_period(64 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @trace_cpus() {alignment = 8 : i64} : !llvm.array<64 x ptr> {
    %0 = llvm.mlir.zero : !llvm.array<64 x ptr>
    llvm.return %0 : !llvm.array<64 x ptr>
  }
  // TRACE_PEND @trace_pend slots.
  llvm.mlir.global internal @trace_pend(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>
  // Kind names, 16-byte slots, kinds 0 .. TRACE_NAMES - 1.
  llvm.mlir.global internal constant @kind_names("?\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00irq\00\00\00\00\00\00\00\00\00\00\00\00\00exc\00\00\00\00\00\00\00\00\00\00\00\00\00panic\00\00\00\00\00\00\00\00\00\00\00switch\00\00\00\00\00\00\00\00\00\00wake\00\00\00\00\00\00\00\00\00\00\00\00virtio\00\00\00\00\00\00\00\00\00\00timer\00\00\00\00\00\00\00\00\00\00\00lat-irq\00\00\00\00\00\00\00\00\00lat-wake\00\00\00\00\00\00\00\00lat-virtio\00\00\00\00\00\00sample\00\00\00\00\00\00\00\00\00\00stack\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global external @cpu_count() : i64

  llvm.func @cpu_id() -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @clock_tsc_hz() -> i64
  llvm.func @sched_task_id(!llvm.ptr) -> i64
  llvm.func @sched_poke_all()
  llvm.func @sched_tick_restart(i64)
  llvm.func @ksym_walk(i64, !llvm.ptr, i64) -> i64
  llvm.func @dds_add(!llvm.ptr, i64)
  llvm.func @dds_reset(!llvm.ptr)
  llvm.func @dds_count(!llvm.ptr) -> i64
  llvm.func @dds_merge_bins(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @dds_merge_rest(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @dds_quantile(!llvm.ptr, i64) -> i64

  func.func @trace_on(%kind: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @trace_mask : !llvm.ptr
    %m = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %s = arith.shrui %m, %kind : i64
    %b = arith.andi %s, %c1 : i64
    %on = arith.cmpi ne, %b, %c0 : i64
    return %on : i1
  }

  func.func @trace_mask_get() -> i64 {
    %g = llvm.mlir.addressof @trace_mask : !llvm.ptr
    %m = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %m : i64
  }

  func.func @trace_period_get() -> i64 {
    %g = llvm.mlir.addressof @trace_period : !llvm.ptr
    %n = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @trace_set_period(%n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi sgt, %n, %c0 : i64
    scf.if %ok {
      %g = llvm.mlir.addressof @trace_period : !llvm.ptr
      llvm.store %n, %g atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %r = arith.select %ok, %c0, %einval : i64
    return %r : i64
  }

  // cpu's trace state, null when out of range or not allocated.
  func.func private @cpu_state(%cpu: i64) -> !llvm.ptr {
    %max = layout.constant @MAX_CPUS
    %in = arith.cmpi ult, %cpu, %max : i64
    %r = scf.if %in -> (!llvm.ptr) {
      %g = llvm.mlir.addressof @trace_cpus : !llvm.ptr
      %p = llvm.getelementptr %g[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %s = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      scf.yield %s : !llvm.ptr
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Allocates the state of every CPU that has none; false when out of
  // memory.  Concurrent callers publish with a CAS; the loser frees its own.
  func.func private @ensure_rings() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %ncp = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %ncp : !llvm.ptr -> i64
    %sz = layout.size @trace_cpu
    %g = llvm.mlir.addressof @trace_cpus : !llvm.ptr
    %ok = scf.for %cpu = %c0 to %n step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %slot = llvm.getelementptr %g[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %cur = llvm.load %slot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %cur, %z : !llvm.ptr
      %r = scf.if %none -> (i1) {
        %p = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
        %got = llvm.icmp "ne" %p, %z : !llvm.ptr
        scf.if %got {
          %x = llvm.cmpxchg %slot, %z, %p acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
          %won = llvm.extractvalue %x[1] : !llvm.struct<(ptr, i1)>
          scf.if %won {
          } else {
            llvm.call @free(%p) : (!llvm.ptr) -> ()
          }
        }
        scf.yield %got : i1
      } else {
        scf.yield %true : i1
      }
      %a = arith.andi %acc, %r : i1
      scf.yield %a : i1
    }
    return %ok : i1
  }

  // Empties every CPU's latency statistics and the in-flight table.
  func.func private @lat_reset() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = layout.constant @MAX_CPUS
    scf.for %cpu = %c0 to %max step %c1 : i64 {
      %s = func.call @cpu_state(%cpu) : (i64) -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %has = llvm.icmp "ne" %s, %z : !llvm.ptr
      scf.if %has {
        %nk = layout.constant @TRACE_LAT_KINDS
        scf.for %k = %c0 to %nk step %c1 : i64 {
          %sk = layout.addr %s, @trace_cpu::@lat[%k] : !llvm.ptr
          llvm.call @dds_reset(%sk) : (!llvm.ptr) -> ()
        }
        layout.store %c0, %s, @trace_cpu::@lat_head atomic release : i64, !llvm.ptr
      }
    }
    %pend = llvm.mlir.addressof @trace_pend : !llvm.ptr
    %np = layout.constant @TRACE_PEND
    %esz = layout.size @trace_pend
    scf.for %i = %c0 to %np step %c1 : i64 {
      %o = arith.muli %i, %esz : i64
      %e = llvm.getelementptr %pend[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %c0, %e, @trace_pend::@key atomic release : i64, !llvm.ptr
    }
    return
  }

  func.func @trace_set_mask(%mask: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %any = arith.cmpi ne, %mask, %c0 : i64
    %ok = scf.if %any -> (i1) {
      %r = func.call @ensure_rings() : () -> i1
      scf.yield %r : i1
    } else {
      scf.yield %true : i1
    }
    scf.if %ok {
      %g = llvm.mlir.addressof @trace_mask : !llvm.ptr
      %old = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      // Latency bits TRACE_LAT .. TRACE_LAT + TRACE_LAT_KINDS - 1.
      %lat = arith.constant 1792 : i64
      %m1 = arith.constant -1 : i64
      %nold = arith.xori %old, %m1 : i64
      %fresh0 = arith.andi %mask, %nold : i64
      %fresh = arith.andi %fresh0, %lat : i64
      %newlat = arith.cmpi ne, %fresh, %c0 : i64
      scf.if %newlat {
        func.call @lat_reset() : () -> ()
      }
      llvm.store %mask, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      // Newly enabled stack samples: tick-stopped CPUs restart their tick
      // (the store above is ordered before the poke's fence).
      %ks = layout.constant @TRACE_SAMPLE
      %sbit = arith.shli %one, %ks : i64
      %fresh_s = arith.andi %fresh0, %sbit : i64
      %newsample = arith.cmpi ne, %fresh_s, %c0 : i64
      scf.if %newsample {
        llvm.call @sched_poke_all() : () -> ()
        // The poke skips this CPU: restart its own tick here.
        %fl = native.irq_save
        %me = llvm.call @cpu_id() : () -> i64
        llvm.call @sched_tick_restart(%me) : (i64) -> ()
        native.irq_restore %fl
      }
    }
    %r = arith.select %ok, %c0, %enomem : i64
    return %r : i64
  }

  //===-- writers (owning CPU, interrupts saved) ---------------------------===//

  func.func private @local() -> !llvm.ptr {
    %cpu = llvm.call @cpu_id() : () -> i64
    %s = func.call @cpu_state(%cpu) : (i64) -> !llvm.ptr
    return %s : !llvm.ptr
  }

  // Appends {now, head, kind, a, b} to s's ring.
  func.func private @push(%s: !llvm.ptr, %kind: i64, %a: i64, %b: i64) {
    %c1 = arith.constant 1 : i64
    %ring = layout.constant @TRACE_RING
    %mask = arith.subi %ring, %c1 : i64
    %h = layout.load %s, @trace_cpu::@head : !llvm.ptr -> i64
    %i = arith.andi %h, %mask : i64
    %r = layout.addr %s, @trace_cpu::@recs[%i] : !llvm.ptr
    %t = native.rdtsc
    %h32 = arith.trunci %h : i64 to i32
    %k16 = arith.trunci %kind : i64 to i16
    // Per-record seqlock (header): busy, release fence, fields, then the
    // record's own sequence number.
    %ones = arith.constant -1 : i32
    %busy = arith.xori %h32, %ones : i32
    layout.store %busy, %r, @trace_rec::@seq atomic monotonic : i32, !llvm.ptr
    llvm.fence release
    layout.store %t, %r, @trace_rec::@tsc atomic monotonic : i64, !llvm.ptr
    layout.store %k16, %r, @trace_rec::@kind atomic monotonic : i16, !llvm.ptr
    layout.store %a, %r, @trace_rec::@a atomic monotonic : i64, !llvm.ptr
    layout.store %b, %r, @trace_rec::@b atomic monotonic : i64, !llvm.ptr
    layout.store %h32, %r, @trace_rec::@seq atomic release : i32, !llvm.ptr
    %h1 = arith.addi %h, %c1 : i64
    layout.store %h1, %s, @trace_cpu::@head atomic release : i64, !llvm.ptr
    return
  }

  func.func @trace_event(%kind: i64, %a: i64, %b: i64) {
    %on = func.call @trace_on(%kind) : (i64) -> i1
    scf.if %on {
      %fl = native.irq_save
      %s = func.call @local() : () -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %has = llvm.icmp "ne" %s, %z : !llvm.ptr
      scf.if %has {
        func.call @push(%s, %kind, %a, %b) : (!llvm.ptr, i64, i64, i64) -> ()
      }
      native.irq_restore %fl
    }
    return
  }

  // True for every trace_period-th sampled operation on s's CPU.
  func.func private @lat_sample(%s: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %left = layout.load %s, @trace_cpu::@lat_left : !llvm.ptr -> i64
    %due = arith.cmpi ule, %left, %c1 : i64
    %n = func.call @trace_period_get() : () -> i64
    %l1 = arith.subi %left, %c1 : i64
    %next = arith.select %due, %n, %l1 : i64
    layout.store %next, %s, @trace_cpu::@lat_left : i64, !llvm.ptr
    return %due : i1
  }

  // Adds a sample to s (its own CPU, interrupts off).
  func.func private @lat_add(%s: !llvm.ptr, %lk: i64, %cycles: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %v = arith.maxsi %cycles, %c0 : i64
    %sk = layout.addr %s, @trace_cpu::@lat[%lk] : !llvm.ptr
    llvm.call @dds_add(%sk, %v) : (!llvm.ptr, i64) -> ()
    %last = layout.constant @TRACE_LAT_LAST
    %lmask = arith.subi %last, %c1 : i64
    %lh = layout.load %s, @trace_cpu::@lat_head : !llvm.ptr -> i64
    %li = arith.andi %lh, %lmask : i64
    %r = layout.addr %s, @trace_cpu::@lat_last[%li] : !llvm.ptr
    %lh32 = arith.trunci %lh : i64 to i32
    %ones = arith.constant -1 : i32
    %busy = arith.xori %lh32, %ones : i32
    %lk32 = arith.trunci %lk : i64 to i32
    layout.store %busy, %r, @trace_lat_rec::@seq atomic monotonic : i32, !llvm.ptr
    llvm.fence release
    layout.store %now, %r, @trace_lat_rec::@tsc atomic monotonic : i64, !llvm.ptr
    layout.store %lk32, %r, @trace_lat_rec::@kind atomic monotonic : i32, !llvm.ptr
    layout.store %v, %r, @trace_lat_rec::@cycles atomic monotonic : i64, !llvm.ptr
    layout.store %lh32, %r, @trace_lat_rec::@seq atomic release : i32, !llvm.ptr
    %lh1 = arith.addi %lh, %c1 : i64
    layout.store %lh1, %s, @trace_cpu::@lat_head atomic release : i64, !llvm.ptr
    return
  }

  func.func @trace_lat_record(%lk: i64, %cycles: i64) {
    %fl = native.irq_save
    %s = func.call @local() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %s, %z : !llvm.ptr
    scf.if %has {
      %now = native.rdtsc
      func.call @lat_add(%s, %lk, %cycles, %now) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    native.irq_restore %fl
    return
  }

  // Mask bit of latency kind lk.
  func.func private @lat_on(%lk: i64) -> i1 {
    %base = layout.constant @TRACE_LAT
    %k = arith.addi %base, %lk : i64
    %on = func.call @trace_on(%k) : (i64) -> i1
    return %on : i1
  }

  // The in-flight slot of key (Fibonacci hashing, Knuth TAOCP 6.4).
  func.func private @pend_slot(%key: i64) -> !llvm.ptr {
    %phi = arith.constant -7046029254386353131 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %h = arith.muli %key, %phi : i64
    %top = arith.shrui %h, %c56 : i64
    %np = layout.constant @TRACE_PEND
    %m = arith.subi %np, %c1 : i64
    %i = arith.andi %top, %m : i64
    %pend = llvm.mlir.addressof @trace_pend : !llvm.ptr
    %esz = layout.size @trace_pend
    %o = arith.muli %i, %esz : i64
    %e = llvm.getelementptr %pend[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }

  // Starts a sampled operation of latency kind lk identified by key != 0.
  func.func private @lat_begin(%lk: i64, %key: i64) {
    %on = func.call @lat_on(%lk) : (i64) -> i1
    scf.if %on {
      %c0 = arith.constant 0 : i64
      %fl = native.irq_save
      %s = func.call @local() : () -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %has = llvm.icmp "ne" %s, %z : !llvm.ptr
      scf.if %has {
        %take = func.call @lat_sample(%s) : (!llvm.ptr) -> i1
        scf.if %take {
          %e = func.call @pend_slot(%key) : (i64) -> !llvm.ptr
          %kp = layout.addr %e, @trace_pend::@key : !llvm.ptr
          %tp = layout.addr %e, @trace_pend::@tsc : !llvm.ptr
          %old = llvm.load %kp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
          %t0 = llvm.load %tp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
          %now = native.rdtsc
          %hz = llvm.call @clock_tsc_hz() : () -> i64
          %age = arith.subi %now, %t0 : i64
          %free = arith.cmpi eq, %old, %c0 : i64
          %same = arith.cmpi eq, %old, %key : i64
          %stale = arith.cmpi ugt, %age, %hz : i64
          %f1 = arith.ori %free, %same : i1
          %claim = arith.ori %f1, %stale : i1
          scf.if %claim {
            %x = llvm.cmpxchg %kp, %old, %key acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
            %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
            scf.if %won {
              llvm.store %now, %tp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            }
          }
        }
      }
      native.irq_restore %fl
    }
    return
  }

  // Ends the sampled operation `key` if its start is in flight.
  func.func private @lat_end(%lk: i64, %key: i64) {
    %on = func.call @lat_on(%lk) : (i64) -> i1
    scf.if %on {
      %c0 = arith.constant 0 : i64
      %e = func.call @pend_slot(%key) : (i64) -> !llvm.ptr
      %kp = layout.addr %e, @trace_pend::@key : !llvm.ptr
      %k = llvm.load %kp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %mine = arith.cmpi eq, %k, %key : i64
      scf.if %mine {
        %tp = layout.addr %e, @trace_pend::@tsc : !llvm.ptr
        %t0 = llvm.load %tp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %x = llvm.cmpxchg %kp, %key, %c0 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
        %valid = arith.cmpi ne, %t0, %c0 : i64
        %use = arith.andi %won, %valid : i1
        scf.if %use {
          %now = native.rdtsc
          %d = arith.subi %now, %t0 : i64
          func.call @trace_lat_record(%lk, %d) : (i64, i64) -> ()
        }
      }
    }
    return
  }

  //===-- hooks ------------------------------------------------------------===//

  // Interrupt entry (core/idt.mlir r0_irq): records the vector and the
  // interrupted rip; returns the entry TSC when this interrupt is sampled,
  // else 0, for trace_irq_exit.
  func.func @trace_irq_enter(%vec: i64, %rip: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ki = layout.constant @TRACE_IRQ
    func.call @trace_event(%ki, %vec, %rip) : (i64, i64, i64) -> ()
    %lk = layout.constant @TRACE_LAT_IRQ
    %on = func.call @lat_on(%lk) : (i64) -> i1
    %t0 = scf.if %on -> (i64) {
      %s = func.call @local() : () -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %has = llvm.icmp "ne" %s, %z : !llvm.ptr
      %t = scf.if %has -> (i64) {
        %take = func.call @lat_sample(%s) : (!llvm.ptr) -> i1
        %now = native.rdtsc
        %v = arith.select %take, %now, %c0 : i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %t : i64
    } else {
      scf.yield %c0 : i64
    }
    return %t0 : i64
  }

  func.func @trace_irq_exit(%t0: i64) {
    %c0 = arith.constant 0 : i64
    %sampled = arith.cmpi ne, %t0, %c0 : i64
    scf.if %sampled {
      %now = native.rdtsc
      %d = arith.subi %now, %t0 : i64
      %lk = layout.constant @TRACE_LAT_IRQ
      func.call @trace_lat_record(%lk, %d) : (i64, i64) -> ()
    }
    return
  }

  // Task switch prev -> next (sched/task.mlir schedule_from): the switch
  // event, and the end of next's sampled wake-up latency.
  func.func @trace_switch(%prev: !llvm.ptr, %next: !llvm.ptr) {
    %ks = layout.constant @TRACE_SWITCH
    %on = func.call @trace_on(%ks) : (i64) -> i1
    scf.if %on {
      %a = llvm.call @sched_task_id(%prev) : (!llvm.ptr) -> i64
      %b = llvm.call @sched_task_id(%next) : (!llvm.ptr) -> i64
      func.call @trace_event(%ks, %a, %b) : (i64, i64, i64) -> ()
    }
    %lk = layout.constant @TRACE_LAT_WAKE
    %key = llvm.ptrtoint %next : !llvm.ptr to i64
    func.call @lat_end(%lk, %key) : (i64, i64) -> ()
    return
  }

  // Wake-up of t (sched/task.mlir sched_wake); `blocked`: t was blocked,
  // so the wake-up starts a sampled wake-to-run latency.
  func.func @trace_wake(%t: !llvm.ptr, %blocked: i1) {
    %kw = layout.constant @TRACE_WAKE
    %on = func.call @trace_on(%kw) : (i64) -> i1
    scf.if %on {
      %a = llvm.call @sched_task_id(%t) : (!llvm.ptr) -> i64
      %cpu = layout.load %t, @task::@cpu : !llvm.ptr -> i64
      func.call @trace_event(%kw, %a, %cpu) : (i64, i64, i64) -> ()
    }
    scf.if %blocked {
      %lk = layout.constant @TRACE_LAT_WAKE
      %key = llvm.ptrtoint %t : !llvm.ptr to i64
      func.call @lat_begin(%lk, %key) : (i64, i64) -> ()
    }
    return
  }

  // A virtio request's key: queue address (below 2^48) and chain head.
  func.func private @vq_key(%q: !llvm.ptr, %head: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %qi = llvm.ptrtoint %q : !llvm.ptr to i64
    %hi = arith.shli %qi, %c16 : i64
    %k = arith.ori %hi, %head : i64
    return %k : i64
  }

  // Chain `head` added to queue q, before it is published (io/virtio.mlir).
  func.func @trace_vq_submit(%q: !llvm.ptr, %head: i64) {
    %lk = layout.constant @TRACE_LAT_VIRTIO
    %key = func.call @vq_key(%q, %head) : (!llvm.ptr, i64) -> i64
    func.call @lat_begin(%lk, %key) : (i64, i64) -> ()
    return
  }

  // Used element `head` (length len) taken off queue q.
  func.func @trace_vq_complete(%q: !llvm.ptr, %head: i64, %len: i64) {
    %kv = layout.constant @TRACE_VIRTIO
    %qi = llvm.ptrtoint %q : !llvm.ptr to i64
    func.call @trace_event(%kv, %qi, %len) : (i64, i64, i64) -> ()
    %lk = layout.constant @TRACE_LAT_VIRTIO
    %key = func.call @vq_key(%q, %head) : (!llvm.ptr, i64) -> i64
    func.call @lat_end(%lk, %key) : (i64, i64) -> ()
    return
  }

  // Timer callback fn about to run (sched/timer.mlir, sched/wheel.mlir).
  func.func @trace_timer(%fn: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %kt = layout.constant @TRACE_TIMER
    %a = llvm.ptrtoint %fn : !llvm.ptr to i64
    func.call @trace_event(%kt, %a, %c0) : (i64, i64, i64) -> ()
    return
  }

  // Timer tick on this CPU (core/idt.mlir r0_irq, interrupts off): a stack
  // sample of the interrupted context in `frame` (@irq_frame; the
  // interrupted rbp is the word below it).
  func.func @trace_sample(%frame: !llvm.ptr) {
    %ks = layout.constant @TRACE_SAMPLE
    %on = func.call @trace_on(%ks) : (i64) -> i1
    scf.if %on {
      %s = func.call @local() : () -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %has = llvm.icmp "ne" %s, %z : !llvm.ptr
      scf.if %has {
        %c0 = arith.constant 0 : i64
        %c1 = arith.constant 1 : i64
        %c2 = arith.constant 2 : i64
        %depth = layout.constant @TRACE_SAMPLE_DEPTH
        %kst = layout.constant @TRACE_STACK
        %ripp = layout.addr %frame, @irq_frame::@rip : !llvm.ptr
        %rip = llvm.load %ripp : !llvm.ptr -> i64
        %bp = llvm.getelementptr %frame[-1] : (!llvm.ptr) -> !llvm.ptr, i64
        %rbp = llvm.load %bp : !llvm.ptr -> i64
        %buf = llvm.alloca %depth x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %n = llvm.call @ksym_walk(%rbp, %buf, %depth) : (i64, !llvm.ptr, i64) -> i64
        func.call @push(%s, %ks, %rip, %n) : (!llvm.ptr, i64, i64, i64) -> ()
        %n1 = arith.addi %n, %c1 : i64
        %pairs = arith.divui %n1, %c2 : i64
        scf.for %i = %c0 to %pairs step %c1 : i64 {
          %j = arith.muli %i, %c2 : i64
          %pa = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %a = llvm.load %pa : !llvm.ptr -> i64
          %j1 = arith.addi %j, %c1 : i64
          %inb = arith.cmpi ult, %j1, %n : i64
          %b = scf.if %inb -> (i64) {
            %pb = llvm.getelementptr %buf[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %v = llvm.load %pb : !llvm.ptr -> i64
            scf.yield %v : i64
          } else {
            scf.yield %c0 : i64
          }
          func.call @push(%s, %kst, %a, %b) : (!llvm.ptr, i64, i64, i64) -> ()
        }
      }
    }
    return
  }

  //===-- readers ----------------------------------------------------------===//

  func.func @trace_head(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %s = func.call @cpu_state(%cpu) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %s, %z : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %h = layout.load %s, @trace_cpu::@head atomic acquire : !llvm.ptr -> i64
      scf.yield %h : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // seq lies in the window [head - size, head) of a ring with head `h`.
  func.func private @in_window(%seq: i64, %h: i64, %size: i64) -> i1 {
    %written = arith.cmpi ult, %seq, %h : i64
    %age = arith.subi %h, %seq : i64
    %kept = arith.cmpi ule, %age, %size : i64
    %r = arith.andi %written, %kept : i1
    return %r : i1
  }

  func.func @trace_rec_read(%cpu: i64, %seq: i64, %out: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %s = func.call @cpu_state(%cpu) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %s, %z : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %ring = layout.constant @TRACE_RING
      %h0 = layout.load %s, @trace_cpu::@head atomic acquire : !llvm.ptr -> i64
      %in0 = func.call @in_window(%seq, %h0, %ring) : (i64, i64, i64) -> i1
      %r2 = scf.if %in0 -> (i1) {
        %mask = arith.subi %ring, %c1 : i64
        %i = arith.andi %seq, %mask : i64
        %rec = layout.addr %s, @trace_cpu::@recs[%i] : !llvm.ptr
        %want = arith.trunci %seq : i64 to i32
        %q = layout.load %rec, @trace_rec::@seq atomic acquire : !llvm.ptr -> i32
        %t = layout.load %rec, @trace_rec::@tsc atomic monotonic : !llvm.ptr -> i64
        %k = layout.load %rec, @trace_rec::@kind atomic monotonic : !llvm.ptr -> i16
        %a = layout.load %rec, @trace_rec::@a atomic monotonic : !llvm.ptr -> i64
        %b = layout.load %rec, @trace_rec::@b atomic monotonic : !llvm.ptr -> i64
        layout.store %t, %out, @trace_rec::@tsc : i64, !llvm.ptr
        layout.store %q, %out, @trace_rec::@seq : i32, !llvm.ptr
        layout.store %k, %out, @trace_rec::@kind : i16, !llvm.ptr
        layout.store %a, %out, @trace_rec::@a : i64, !llvm.ptr
        layout.store %b, %out, @trace_rec::@b : i64, !llvm.ptr
        // The slot held record seq throughout the copy: no writer had
        // marked it busy for a later record (header).
        llvm.fence acquire
        %q2 = layout.load %rec, @trace_rec::@seq atomic monotonic : !llvm.ptr -> i32
        %s1 = arith.cmpi eq, %q, %want : i32
        %s2 = arith.cmpi eq, %q2, %want : i32
        %same = arith.andi %s1, %s2 : i1
        scf.yield %same : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %r2 : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  func.func @trace_kind_name(%kind: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %n = layout.constant @TRACE_NAMES
    %known = arith.cmpi ult, %kind, %n : i64
    %k = arith.select %known, %kind, %c0 : i64
    %o = arith.muli %k, %c16 : i64
    %t = llvm.mlir.addressof @kind_names : !llvm.ptr
    %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @trace_lat_count(%lk: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @MAX_CPUS
    %r = scf.for %cpu = %c0 to %max step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %s = func.call @cpu_state(%cpu) : (i64) -> !llvm.ptr
      %has = llvm.icmp "ne" %s, %z : !llvm.ptr
      %v = scf.if %has -> (i64) {
        %sk = layout.addr %s, @trace_cpu::@lat[%lk] : !llvm.ptr
        %n = llvm.call @dds_count(%sk) : (!llvm.ptr) -> i64
        scf.yield %n : i64
      } else {
        scf.yield %c0 : i64
      }
      %a = arith.addi %acc, %v : i64
      scf.yield %a : i64
    }
    return %r : i64
  }

  func.func @trace_lat_quantile(%lk: i64, %permille: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @dds
    %all = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %all, %z : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %ncpu = layout.constant @MAX_CPUS
      // Every CPU's sample count first (dds_merge_rest needs the count
      // read before the buckets), then the buckets split in ranges of
      // TRACE_MERGE_BINS between tasks (each range sums its buckets over
      // every CPU, no two ranges write the same bucket), then the rest of
      // each CPU's sketch.
      %cnts = llvm.alloca %ncpu x i64 : (i64) -> !llvm.ptr
      scf.for %cpu = %c0 to %ncpu step %c1 : i64 {
        %s = func.call @cpu_state(%cpu) : (i64) -> !llvm.ptr
        %has = llvm.icmp "ne" %s, %z : !llvm.ptr
        %n = scf.if %has -> (i64) {
          %sk = layout.addr %s, @trace_cpu::@lat[%lk] : !llvm.ptr
          %x = llvm.call @dds_count(%sk) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %np = llvm.getelementptr %cnts[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %n, %np : i64, !llvm.ptr
      }
      %nb = layout.constant @DDS_BUCKETS
      %span = layout.constant @TRACE_MERGE_BINS
      %sm1 = arith.subi %span, %c1 : i64
      %nb1 = arith.addi %nb, %sm1 : i64
      %nr = arith.divui %nb1, %span : i64
      work.parallel_for %c0 to %nr {
      ^bb0(%j: i64):
        %lo = arith.muli %j, %span : i64
        %e = arith.addi %lo, %span : i64
        %hi = arith.minui %e, %nb : i64
        scf.for %cpu = %c0 to %ncpu step %c1 : i64 {
          %np = llvm.getelementptr %cnts[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %n = llvm.load %np : !llvm.ptr -> i64
          %some = arith.cmpi ne, %n, %c0 : i64
          scf.if %some {
            %s = func.call @cpu_state(%cpu) : (i64) -> !llvm.ptr
            %sk = layout.addr %s, @trace_cpu::@lat[%lk] : !llvm.ptr
            llvm.call @dds_merge_bins(%all, %sk, %lo, %hi) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
          }
        }
        work.parallel_yield
      }
      scf.for %cpu = %c0 to %ncpu step %c1 : i64 {
        %np = llvm.getelementptr %cnts[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %n = llvm.load %np : !llvm.ptr -> i64
        %some = arith.cmpi ne, %n, %c0 : i64
        scf.if %some {
          %s = func.call @cpu_state(%cpu) : (i64) -> !llvm.ptr
          %sk = layout.addr %s, @trace_cpu::@lat[%lk] : !llvm.ptr
          llvm.call @dds_merge_rest(%all, %sk, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
      }
      %q = llvm.call @dds_quantile(%all, %permille) : (!llvm.ptr, i64) -> i64
      llvm.call @free(%all) : (!llvm.ptr) -> ()
      scf.yield %q : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  func.func @trace_lat_head(%cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %s = func.call @cpu_state(%cpu) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %s, %z : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %h = layout.load %s, @trace_cpu::@lat_head atomic acquire : !llvm.ptr -> i64
      scf.yield %h : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @trace_lat_read(%cpu: i64, %seq: i64, %out: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %s = func.call @cpu_state(%cpu) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %s, %z : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %last = layout.constant @TRACE_LAT_LAST
      %h0 = layout.load %s, @trace_cpu::@lat_head atomic acquire : !llvm.ptr -> i64
      %in0 = func.call @in_window(%seq, %h0, %last) : (i64, i64, i64) -> i1
      %r2 = scf.if %in0 -> (i1) {
        %mask = arith.subi %last, %c1 : i64
        %i = arith.andi %seq, %mask : i64
        %rec = layout.addr %s, @trace_cpu::@lat_last[%i] : !llvm.ptr
        %want = arith.trunci %seq : i64 to i32
        %q = layout.load %rec, @trace_lat_rec::@seq atomic acquire : !llvm.ptr -> i32
        %t = layout.load %rec, @trace_lat_rec::@tsc atomic monotonic : !llvm.ptr -> i64
        %k = layout.load %rec, @trace_lat_rec::@kind atomic monotonic : !llvm.ptr -> i32
        %c = layout.load %rec, @trace_lat_rec::@cycles atomic monotonic : !llvm.ptr -> i64
        layout.store %t, %out, @trace_lat_rec::@tsc : i64, !llvm.ptr
        layout.store %q, %out, @trace_lat_rec::@seq : i32, !llvm.ptr
        layout.store %k, %out, @trace_lat_rec::@kind : i32, !llvm.ptr
        layout.store %c, %out, @trace_lat_rec::@cycles : i64, !llvm.ptr
        llvm.fence acquire
        %q2 = layout.load %rec, @trace_lat_rec::@seq atomic monotonic : !llvm.ptr -> i32
        %s1 = arith.cmpi eq, %q, %want : i32
        %s2 = arith.cmpi eq, %q2, %want : i32
        %same = arith.andi %s1, %s2 : i1
        scf.yield %same : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %r2 : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }
}
