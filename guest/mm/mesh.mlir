// Meshing pool for cold small objects (spec 33.7 "physical compaction
// without moving visible pointers"): Powers, Tench, Berger and McGregor,
// "Mesh: Compacting Memory Management for C/C++ Applications" (PLDI
// 2019), in kernel form.
//
// Objects live in 4 KiB virtual spans of a private region (MESH_BASE,
// guest/layout/mesh.mlir), not in the identity map, so the frame behind a
// span can change without any pointer changing.  Each frame (@mesh_frame)
// belongs to one size class (16 .. 512 bytes) and tracks its occupied
// slots in an out-of-band bitmap; allocation and free touch only the
// bitmap, never object memory, and choose a random free slot (Mesh's
// randomized allocation: it makes sparse frames likely to have disjoint
// occupancy).  Up to MESH_MAX_ALIAS spans can alias one frame.
//
// Concurrency (Mesh, sec. 4: per-thread attached MiniHeaps with shuffle
// vectors, a global lock only around attach and detach): each CPU has one
// attached frame per class (@mesh_attach) and a shuffle vector of that
// frame's free slots taken at attach (Fisher-Yates with the CPU's own
// xorshift state); mesh_alloc pops the vector and sets the slot's bit and
// the live count atomically, with preemption disabled and no lock: O(1).
// Only when the vector runs dry does the CPU take the class lock to
// detach the frame (back on the class's list of frames with free slots,
// or released when empty) and attach another (from that list, else a new
// frame, created under the global pool lock that guards the spans and
// the list of all frames).  mesh_free takes the lock of the object's
// class (the span's class is kept beside its frame pointer, @span_cls),
// clears the bit and the live count atomically and, for a detached frame,
// re-lists it or releases it once empty; a frame attached to the freeing
// CPU is detached when it empties.  Frames carry a state: a release
// claims IDLE -> DEAD, so a frame being meshed or relocated is never
// released under them (whoever ends that state releases it if it emptied
// meanwhile).  Lock order: class, then pool.  heap_drain_tick detaches
// every CPU's frames (mesh_detach_cpu).
//
// Meshing: two frames of one class whose occupancy bitmaps are disjoint
// become one: the source frame's live objects are copied to the same
// offsets of the destination frame, the source's spans are remapped onto
// the destination, the bitmaps are merged and the source frame is freed.
// Virtual addresses stay valid, so no pointer is updated.  Candidate pairs
// come from SplitMesher (paper sec. 4.2) over the detached frames at most
// half full: shuffled, split in two halves, and left[i] is tested against
// right[(i + t) mod n/2] for t < 8 probes: O(n) bitmap comparisons per
// class with the paper's probabilistic guarantee for random occupancy.
// mesh_compact searches the 12 classes in parallel (work.parallel_for,
// each under its own class lock; inline below MESH_PAR_FRAMES frames),
// takes the chosen frames off their lists (MESHING), then meshes every
// class's pairs in one batch with two TLB shootdowns in total
// (mm/tlb.mlir): all source spans are made read-only and every CPU
// flushed before the copies (in parallel per class), then remapped and
// flushed again.  A write to a span during that window takes a page
// fault; r0_exception calls mesh_fault, which waits (acknowledging
// shootdowns, as interrupts are off) until the batch is done and retries
// the write.  The locks are taken with interrupts enabled and their spin
// acknowledges shootdowns too, so a meshing CPU never waits on a CPU that
// waits on it.  Meshing and relocation exclude each other (@busy).
// Meshing runs as a memory-pressure shrinker (core/pressure.mlir); its
// cost is two shootdowns per batch, 4 KiB spans in the TLB instead of the
// identity map's 2 MiB pages, and the frame records, against the frames
// it frees (spec 33.7 tradeoff).  test_mesh_compact checks meshing;
// test_mesh_parallel allocates and frees from every CPU at once and
// prints the cycles per mesh_alloc/mesh_free pair; test_mesh_compact_bench
// times a pass over 1152 sparse frames in all 12 classes: median 218 us
// against 309 us with the per-class loops inlined (18 passes each, 6
// boots, 4 vCPUs pinned under SCHED_RR; an image without the classes'
// fork booted alongside), so the classes run in parallel from
// MESH_PAR_FRAMES frames on.
//
// Frames are movable allocations (mm/phys.mlir phys_alloc_movable) with
// a batch relocator (prepare, commit, done): mesh_prepare finds every frame
// of a batch in one pass over the frames (the batch is sorted by address),
// marks them MOVING and makes their spans read-only; phys_offline then
// flushes once, copies the frames in parallel, mesh_commit remaps each,
// one more flush, and mesh_done ends the window (spec 22.2 "movable pools
// need an explicit relocation strategy").

// Eligible objects (spec 33.7): small, written only from task context
// (never from an interrupt handler), not handed to devices (DMA uses
// physical addresses) and not reached by direct-map arithmetic; callers do
// not hold a lock that other CPUs spin on with interrupts disabled (such
// a CPU could not acknowledge a shootdown).  The
// production user is the store's B+tree node handles (store/bptree.mlir):
// many, long-lived and mostly cold.
//
//   mesh_alloc(n) -> p | null    n <= 512 bytes; freed with free()
//   mesh_free(p)                 (free() dispatches mesh addresses here)
//   mesh_compact() -> frames freed by meshing
//   mesh_fault(addr) -> i1       r0_exception: a write fault in a span
//                                being meshed was waited out (retry)
//   mesh_stat(k) -> 0 frames, 1 spans in use, 2 live objects, 3 meshes,
//       4 frames relocated, 5 bytes saved (spans - frames) x 4 KiB,
//       6 + c frames of class c (c < MESH_CLASSES)
//   mesh_detach_cpu()            this CPU's attached frames back (drain)
// Costs: mesh_alloc O(1) from the shuffle vector, O(slots) per attach;
// mesh_free O(1) (plus a shootdown when a frame empties); mesh_compact
// O(frames / classes) per class in parallel; a relocation batch of n
// frames O(frames log n) to find them.
module {
  llvm.mlir.global internal constant @class_sizes(dense<[16, 32, 48, 64, 80, 96, 128, 160, 192, 256, 384, 512]> : tensor<12xi64>) {alignment = 8 : i64} : !llvm.array<12 x i64>
  // @mesh_class per class (MESH_CLASSES x 64 bytes).
  llvm.mlir.global internal @classes(dense<0> : tensor<96xi64>) {alignment = 64 : i64} : !llvm.array<96 x i64>
  // @mesh_attach per CPU and class (MAX_CPUS x MESH_CLASSES x 280 bytes).
  llvm.mlir.global internal @attached(dense<0> : tensor<26880xi64>) {alignment = 64 : i64} : !llvm.array<26880 x i64>
  // Per span: its frame, or (next free span + 1) << 1 | 1 while free; and
  // the class of its frame (constant while the span is live).
  llvm.mlir.global internal @span_frame(dense<0> : tensor<16384xi64>) {alignment = 64 : i64} : !llvm.array<16384 x i64>
  llvm.mlir.global internal @span_cls(dense<0> : tensor<16384xi8>) {alignment = 64 : i64} : !llvm.array<16384 x i8>
  // Free span list head (span + 1, 0 none) and spans ever used.
  llvm.mlir.global internal @span_free(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @span_used(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @all_frames(dense<0> : tensor<2xi64>) {alignment = 16 : i64} : !llvm.array<2 x i64>
  // Guards spans, the list of all frames and frame creation and release.
  llvm.mlir.global internal @pool_lock(0 : i64) {alignment = 64 : i64} : i64
  // Nonzero while a batch has spans read-only.
  llvm.mlir.global internal @meshing(0 : i64) {alignment = 64 : i64} : i64
  // Meshing or a relocation batch in progress (they exclude each other).
  llvm.mlir.global internal @busy(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @setup(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @owner(0 : i64) {alignment = 8 : i64} : i64
  // mesh_compact's pairs: per class MESH_BATCH (dst, src), and counts.
  llvm.mlir.global internal @pairs(dense<0> : tensor<768xi64>) {alignment = 64 : i64} : !llvm.array<768 x i64>
  llvm.mlir.global internal @npairs(dense<0> : tensor<12xi64>) {alignment = 64 : i64} : !llvm.array<12 x i64>
  // The relocation batch between mesh_prepare and mesh_done: frames by
  // batch index (null: gone), batch size.
  llvm.mlir.global internal @moving() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @moving_n(0 : i64) {alignment = 8 : i64} : i64
  // frames, spans in use, live objects, meshes, relocations
  llvm.mlir.global internal @counts(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @msg_badfree("mesh: free of an address that is not a live object\00")

  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @phys_alloc_movable(i64, i64, i64) -> !llvm.ptr
  llvm.func @phys_free(!llvm.ptr)
  llvm.func @phys_relocator_register(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pressure_register(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @paging_mesh_pte(i64) -> !llvm.ptr
  llvm.func @tlb_shootdown()
  llvm.func @tlb_poll()
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @cpu_id() -> i64
  llvm.func @sched_may_block() -> i1
  llvm.func @il_push(!llvm.ptr, !llvm.ptr)
  llvm.func @il_remove(!llvm.ptr)
  llvm.func @il_first(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_next(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @il_linked(!llvm.ptr) -> i1

  //===-- small helpers -------------------------------------------------===//

  func.func private @count_add(%i: i64, %d: i64) {
    %g = llvm.mlir.addressof @counts : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o = llvm.atomicrmw add %p, %d monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  // A pool lock (a class's or @pool_lock): preemption off, interrupts
  // stay enabled and the spin acknowledges TLB shootdowns (header).
  func.func private @lock(%l: !llvm.ptr) {
    %one = arith.constant 1 : i64
    %zero = arith.constant 0 : i64
    llvm.call @preempt_disable() : () -> ()
    scf.while : () -> () {
      %old = llvm.atomicrmw xchg %l, %one acquire {alignment = 8 : i64} : !llvm.ptr, i64
      %busy = arith.cmpi ne, %old, %zero : i64
      scf.if %busy {
        llvm.call @tlb_poll() : () -> ()
        native.pause
      }
      scf.condition(%busy)
    } do {
      scf.yield
    }
    return
  }
  func.func private @unlock(%l: !llvm.ptr) {
    %zero = arith.constant 0 : i64
    llvm.store %zero, %l atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @preempt_enable() : () -> ()
    return
  }
  func.func private @glock() {
    %l = llvm.mlir.addressof @pool_lock : !llvm.ptr
    func.call @lock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @gunlock() {
    %l = llvm.mlir.addressof @pool_lock : !llvm.ptr
    func.call @unlock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @clock(%cp: !llvm.ptr) {
    %l = layout.addr %cp, @mesh_class::@lock : !llvm.ptr
    func.call @lock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @cunlock(%cp: !llvm.ptr) {
    %l = layout.addr %cp, @mesh_class::@lock : !llvm.ptr
    func.call @unlock(%l) : (!llvm.ptr) -> ()
    return
  }

  // xorshift64 (Marsaglia 2003) on the state at st (seeded from the TSC
  // when 0).
  func.func private @xs(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %x00 = llvm.load %st : !llvm.ptr -> i64
    %t = native.rdtsc
    %seed = arith.constant -7046029254386353131 : i64
    %ts = arith.ori %t, %seed : i64
    %fresh = arith.cmpi eq, %x00, %c0 : i64
    %x0 = arith.select %fresh, %ts, %x00 : i64
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x0, %c13 : i64
    %x1 = arith.xori %x0, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    llvm.store %x3, %st : i64, !llvm.ptr
    return %x3 : i64
  }

  func.func private @class_of(%c: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @classes : !llvm.ptr
    %sz = layout.size @mesh_class
    %o = arith.muli %c, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @attach_of(%cpu: i64, %c: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @attached : !llvm.ptr
    %nc = layout.constant @MESH_CLASSES
    %sz = layout.size @mesh_attach
    %row = arith.muli %cpu, %nc : i64
    %i = arith.addi %row, %c : i64
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @span_cls_at(%v: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @span_cls : !llvm.ptr
    %p = llvm.getelementptr %g[%v] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Atomic accessors of a frame's bitmap word and live count.
  func.func private @bits_at(%f: !llvm.ptr, %w: i64) -> !llvm.ptr {
    %p = layout.addr %f, @mesh_frame::@bits[%w] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @live_of(%f: !llvm.ptr) -> i64 {
    %p = layout.addr %f, @mesh_frame::@live : !llvm.ptr
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @class_size(%c: i64) -> i64 {
    %t = llvm.mlir.addressof @class_sizes : !llvm.ptr
    %p = llvm.getelementptr %t[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @slots_of(%c: i64) -> i64 {
    %page = arith.constant 4096 : i64
    %s = func.call @class_size(%c) : (i64) -> i64
    %n = arith.divui %page, %s : i64
    %max = arith.constant 256 : i64
    %r = arith.minui %n, %max : i64
    return %r : i64
  }
  // Frame of a class-list node / all-list node.
  func.func private @frame_of_link(%n: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %o = layout.offset @mesh_frame::@link
    %no = arith.subi %c0, %o : i64
    %f = llvm.getelementptr %n[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %f : !llvm.ptr
  }
  func.func private @frame_of_all(%n: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %o = layout.offset @mesh_frame::@all
    %no = arith.subi %c0, %o : i64
    %f = llvm.getelementptr %n[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %f : !llvm.ptr
  }
  func.func private @span_slot(%v: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @span_frame : !llvm.ptr
    %p = llvm.getelementptr %g[%v] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @span_va(%v: i64) -> i64 {
    %c12 = arith.constant 12 : i64
    %b = layout.constant @MESH_BASE
    %o = arith.shli %v, %c12 : i64
    %a = arith.addi %b, %o : i64
    return %a : i64
  }
  // Sets span v's PTE to pa with flags f (0: unmapped).
  func.func private @set_pte(%v: i64, %pa: i64, %f: i64) {
    %c0 = arith.constant 0 : i64
    %p = llvm.call @paging_mesh_pte(%v) : (i64) -> !llvm.ptr
    %e0 = arith.ori %pa, %f : i64
    %none = arith.cmpi eq, %f, %c0 : i64
    %e = arith.select %none, %c0, %e0 : i64
    llvm.store %e, %p : i64, !llvm.ptr
    return
  }

  // A free span, or -1 (lock held).
  func.func private @span_take() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %hg = llvm.mlir.addressof @span_free : !llvm.ptr
    %h = llvm.load %hg : !llvm.ptr -> i64
    %has = arith.cmpi ne, %h, %c0 : i64
    %r = scf.if %has -> (i64) {
      %v = arith.subi %h, %c1 : i64
      %sp = func.call @span_slot(%v) : (i64) -> !llvm.ptr
      %tag = llvm.load %sp : !llvm.ptr -> i64
      %next = arith.shrui %tag, %c1 : i64
      llvm.store %next, %hg : i64, !llvm.ptr
      scf.yield %v : i64
    } else {
      %ug = llvm.mlir.addressof @span_used : !llvm.ptr
      %u = llvm.load %ug : !llvm.ptr -> i64
      %max = layout.constant @MESH_PAGES
      %room = arith.cmpi ult, %u, %max : i64
      %v = scf.if %room -> (i64) {
        %u1 = arith.addi %u, %c1 : i64
        llvm.store %u1, %ug : i64, !llvm.ptr
        scf.yield %u : i64
      } else {
        scf.yield %neg : i64
      }
      scf.yield %v : i64
    }
    %got = arith.cmpi sge, %r, %c0 : i64
    scf.if %got {
      func.call @count_add(%c1, %c1) : (i64, i64) -> ()
    }
    return %r : i64
  }
  // Returns span v (unmapped, TLBs flushed) to the free list (lock held).
  func.func private @span_put(%v: i64) {
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %hg = llvm.mlir.addressof @span_free : !llvm.ptr
    %h = llvm.load %hg : !llvm.ptr -> i64
    %t0 = arith.shli %h, %c1 : i64
    %tag = arith.ori %t0, %c1 : i64
    %sp = func.call @span_slot(%v) : (i64) -> !llvm.ptr
    llvm.store %tag, %sp : i64, !llvm.ptr
    %v1 = arith.addi %v, %c1 : i64
    llvm.store %v1, %hg : i64, !llvm.ptr
    func.call @count_add(%c1, %neg) : (i64, i64) -> ()
    return
  }

  //===-- set-up ----------------------------------------------------------===//

  // First use: the relocator and the shrinker.  Without the locks (both
  // registrations may allocate or spawn).  @setup goes 0 -> 1 (one caller
  // registers) -> 2 (@owner published); other callers wait for 2, so no
  // frame is allocated before its relocator id is known (a frame of owner
  // 0 could never be moved, keeping its hot block from going offline).
  func.func private @ensure_setup() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %g = llvm.mlir.addressof @setup : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %fresh = arith.cmpi ne, %v, %c2 : i64
    scf.if %fresh {
      %pair = llvm.cmpxchg %g, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
      %first = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
      scf.if %first {
        %z = llvm.mlir.zero : !llvm.ptr
        %fp = work.fn_addr @mesh_prepare
        %fc = work.fn_addr @mesh_commit
        %fd = work.fn_addr @mesh_done
        %id = llvm.call @phys_relocator_register(%fp, %fc, %fd, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %ok = arith.cmpi sgt, %id, %c0 : i64
        %own = arith.select %ok, %id, %c0 : i64
        %og = llvm.mlir.addressof @owner : !llvm.ptr
        llvm.store %own, %og atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %fs = work.fn_addr @mesh_shrink
        %r = llvm.call @pressure_register(%fs, %z) : (!llvm.ptr, !llvm.ptr) -> i64
        llvm.store %c2, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      } else {
        scf.while : () -> () {
          %s = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
          %wait = arith.cmpi ne, %s, %c2 : i64
          scf.if %wait {
            native.pause
          }
          scf.condition(%wait)
        } do {
          scf.yield
        }
      }
    }
    return
  }

  //===-- frames ------------------------------------------------------------===//

  // A new frame of class cls (memory, record and span; no lock held on
  // entry, the pool lock taken for the span), or null.  Not listed in its
  // class: the caller attaches it.
  func.func private @new_frame(%cls: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %og = llvm.mlir.addressof @owner : !llvm.ptr
    %own = llvm.load %og atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %np = work.percpu_ref @percpu::@node
    %node = llvm.load %np : !llvm.ptr -> i64
    %pg = llvm.call @phys_alloc_movable(%c0, %node, %own) : (i64, i64, i64) -> !llvm.ptr
    %rsz = layout.size @mesh_frame
    %rec = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %pgnull = llvm.icmp "eq" %pg, %z : !llvm.ptr
    %recnull = llvm.icmp "eq" %rec, %z : !llvm.ptr
    %oom = arith.ori %pgnull, %recnull : i1
    %r = scf.if %oom -> (!llvm.ptr) {
      scf.if %pgnull {
      } else {
        llvm.call @phys_free(%pg) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%rec) : (!llvm.ptr) -> ()
      scf.yield %z : !llvm.ptr
    } else {
      func.call @glock() : () -> ()
      %v = func.call @span_take() : () -> i64
      %nospan = arith.cmpi slt, %v, %c0 : i64
      %f = scf.if %nospan -> (!llvm.ptr) {
        func.call @gunlock() : () -> ()
        llvm.call @phys_free(%pg) : (!llvm.ptr) -> ()
        llvm.call @free(%rec) : (!llvm.ptr) -> ()
        scf.yield %z : !llvm.ptr
      } else {
        %pa = llvm.ptrtoint %pg : !llvm.ptr to i64
        layout.store %pa, %rec, @mesh_frame::@pa : i64, !llvm.ptr
        layout.store %cls, %rec, @mesh_frame::@cls : i64, !llvm.ptr
        layout.store %c1, %rec, @mesh_frame::@nalias : i64, !llvm.ptr
        layout.store %v, %rec, @mesh_frame::@alias[%c0] : i64, !llvm.ptr
        %ri = llvm.ptrtoint %rec : !llvm.ptr to i64
        %sp = func.call @span_slot(%v) : (i64) -> !llvm.ptr
        llvm.store %ri, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %cl8 = arith.trunci %cls : i64 to i8
        %cpp = func.call @span_cls_at(%v) : (i64) -> !llvm.ptr
        llvm.store %cl8, %cpp : i8, !llvm.ptr
        %rw = arith.constant 3 : i64
        func.call @set_pte(%v, %pa, %rw) : (i64, i64, i64) -> ()
        %ag = llvm.mlir.addressof @all_frames : !llvm.ptr
        %an = layout.addr %rec, @mesh_frame::@all : !llvm.ptr
        llvm.call @il_push(%ag, %an) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @count_add(%c0, %c1) : (i64, i64) -> ()
        func.call @gunlock() : () -> ()
        scf.yield %rec : !llvm.ptr
      }
      scf.yield %f : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Releases frame f, already claimed DEAD, whose objects are all gone:
  // off its class list, spans unmapped and flushed, spans, memory and
  // record returned.  Class lock held (the pool lock taken inside).
  func.func private @release_frame(%f: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %ln = layout.addr %f, @mesh_frame::@link : !llvm.ptr
    %linked = llvm.call @il_linked(%ln) : (!llvm.ptr) -> i1
    scf.if %linked {
      llvm.call @il_remove(%ln) : (!llvm.ptr) -> ()
    }
    %cls = layout.load %f, @mesh_frame::@cls : !llvm.ptr -> i64
    %cp = func.call @class_of(%cls) : (i64) -> !llvm.ptr
    %fr0 = layout.load %cp, @mesh_class::@frames : !llvm.ptr -> i64
    %fr1 = arith.subi %fr0, %c1 : i64
    layout.store %fr1, %cp, @mesh_class::@frames : i64, !llvm.ptr
    %na = layout.load %f, @mesh_frame::@nalias : !llvm.ptr -> i64
    scf.for %i = %c0 to %na step %c1 : i64 {
      %v = layout.load %f, @mesh_frame::@alias[%i] : !llvm.ptr -> i64
      func.call @set_pte(%v, %c0, %c0) : (i64, i64, i64) -> ()
    }
    llvm.call @tlb_shootdown() : () -> ()
    func.call @glock() : () -> ()
    %an = layout.addr %f, @mesh_frame::@all : !llvm.ptr
    llvm.call @il_remove(%an) : (!llvm.ptr) -> ()
    scf.for %i = %c0 to %na step %c1 : i64 {
      %v = layout.load %f, @mesh_frame::@alias[%i] : !llvm.ptr -> i64
      func.call @span_put(%v) : (i64) -> ()
    }
    func.call @count_add(%c0, %neg) : (i64, i64) -> ()
    func.call @gunlock() : () -> ()
    %pa = layout.load %f, @mesh_frame::@pa : !llvm.ptr -> i64
    %pg = llvm.inttoptr %pa : i64 to !llvm.ptr
    llvm.call @phys_free(%pg) : (!llvm.ptr) -> ()
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    return
  }

  // Class lock held: a detached frame that holds nothing is released
  // (claiming IDLE -> DEAD: one being meshed or relocated is released by
  // whoever ends that); one with free slots goes on its class list.
  func.func private @settle(%f: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %ownp = layout.addr %f, @mesh_frame::@owner : !llvm.ptr
    %own = llvm.load %ownp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %detached = arith.cmpi eq, %own, %c0 : i64
    scf.if %detached {
      %live = func.call @live_of(%f) : (!llvm.ptr) -> i64
      %stp = layout.addr %f, @mesh_frame::@state : !llvm.ptr
      %empty = arith.cmpi eq, %live, %c0 : i64
      scf.if %empty {
        %idle = layout.constant @MESH_IDLE
        %dead = layout.constant @MESH_DEAD
        %pair = llvm.cmpxchg %stp, %idle, %dead acq_rel monotonic : !llvm.ptr, i64
        %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        scf.if %ok {
          func.call @release_frame(%f) : (!llvm.ptr) -> ()
        }
      } else {
        %st = llvm.load %stp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %mesh = layout.constant @MESH_MESHING
        %inpair = arith.cmpi eq, %st, %mesh : i64
        %cls = layout.load %f, @mesh_frame::@cls : !llvm.ptr -> i64
        %cap = func.call @slots_of(%cls) : (i64) -> i64
        %room = arith.cmpi ult, %live, %cap : i64
        %ln = layout.addr %f, @mesh_frame::@link : !llvm.ptr
        %linked = llvm.call @il_linked(%ln) : (!llvm.ptr) -> i1
        %t = arith.constant true
        %nl = arith.xori %linked, %t : i1
        %np = arith.xori %inpair, %t : i1
        %a = arith.andi %room, %nl : i1
        %push = arith.andi %a, %np : i1
        scf.if %push {
          %cp = func.call @class_of(%cls) : (i64) -> !llvm.ptr
          %head = layout.addr %cp, @mesh_class::@partial : !llvm.ptr
          llvm.call @il_push(%head, %ln) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      }
    }
    return
  }

  // Detaches the attached frame of `at` (class lock held): back to its
  // class (settle) and the vector emptied.
  func.func private @detach(%at: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %f = layout.load %at, @mesh_attach::@frame : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %f, %z : !llvm.ptr
    scf.if %has {
      %ownp = layout.addr %f, @mesh_frame::@owner : !llvm.ptr
      llvm.store %c0, %ownp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      layout.store %z, %at, @mesh_attach::@frame : !llvm.ptr, !llvm.ptr
      layout.store %c0, %at, @mesh_attach::@left : i64, !llvm.ptr
      func.call @settle(%f) : (!llvm.ptr) -> ()
    }
    return
  }

  // Attaches a frame of class cls to this CPU's slot `at` (preemption
  // off): the old frame detached, a listed frame (else a new one) taken,
  // its free slots shuffled into the vector.  False when none can be had.
  func.func private @refill(%at: !llvm.ptr, %cls: i64, %cpu: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cp = func.call @class_of(%cls) : (i64) -> !llvm.ptr
    %head = layout.addr %cp, @mesh_class::@partial : !llvm.ptr
    %cap = func.call @slots_of(%cls) : (i64) -> i64
    func.call @clock(%cp) : (!llvm.ptr) -> ()
    func.call @detach(%at) : (!llvm.ptr) -> ()
    %n0 = llvm.call @il_first(%head) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %n0, %z : !llvm.ptr
    %f = scf.if %none -> (!llvm.ptr) {
      func.call @cunlock(%cp) : (!llvm.ptr) -> ()
      %nf = func.call @new_frame(%cls) : (i64) -> !llvm.ptr
      func.call @clock(%cp) : (!llvm.ptr) -> ()
      %got = llvm.icmp "ne" %nf, %z : !llvm.ptr
      scf.if %got {
        %fr0 = layout.load %cp, @mesh_class::@frames : !llvm.ptr -> i64
        %fr1 = arith.addi %fr0, %c1 : i64
        layout.store %fr1, %cp, @mesh_class::@frames : i64, !llvm.ptr
      }
      scf.yield %nf : !llvm.ptr
    } else {
      llvm.call @il_remove(%n0) : (!llvm.ptr) -> ()
      %f0 = func.call @frame_of_link(%n0) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %f0 : !llvm.ptr
    }
    %have = llvm.icmp "ne" %f, %z : !llvm.ptr
    scf.if %have {
      %own = arith.addi %cpu, %c1 : i64
      %ownp = layout.addr %f, @mesh_frame::@owner : !llvm.ptr
      llvm.store %own, %ownp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      // Free slots in order, then Fisher-Yates.
      %k = scf.for %s = %c0 to %cap step %c1 iter_args(%n = %c0) -> (i64) : i64 {
        %w = arith.shrui %s, %c6 : i64
        %b = arith.andi %s, %c63 : i64
        %bp = func.call @bits_at(%f, %w) : (!llvm.ptr, i64) -> !llvm.ptr
        %word = llvm.load %bp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %m = arith.shli %c1, %b : i64
        %x = arith.andi %word, %m : i64
        %free = arith.cmpi eq, %x, %c0 : i64
        %n1 = scf.if %free -> (i64) {
          %s8 = arith.trunci %s : i64 to i8
          layout.store %s8, %at, @mesh_attach::@vec[%n] : i8, !llvm.ptr
          %nn = arith.addi %n, %c1 : i64
          scf.yield %nn : i64
        } else {
          scf.yield %n : i64
        }
        scf.yield %n1 : i64
      }
      %rng = layout.addr %at, @mesh_attach::@rng : !llvm.ptr
      scf.for %i0 = %c1 to %k step %c1 : i64 {
        %i = arith.subi %k, %i0 : i64
        %r = func.call @xs(%rng) : (!llvm.ptr) -> i64
        %i1 = arith.addi %i, %c1 : i64
        %j = arith.remui %r, %i1 : i64
        %a = layout.load %at, @mesh_attach::@vec[%i] : !llvm.ptr -> i8
        %bv = layout.load %at, @mesh_attach::@vec[%j] : !llvm.ptr -> i8
        layout.store %bv, %at, @mesh_attach::@vec[%i] : i8, !llvm.ptr
        layout.store %a, %at, @mesh_attach::@vec[%j] : i8, !llvm.ptr
      }
      layout.store %f, %at, @mesh_attach::@frame : !llvm.ptr, !llvm.ptr
      layout.store %k, %at, @mesh_attach::@left : i64, !llvm.ptr
    }
    func.call @cunlock(%cp) : (!llvm.ptr) -> ()
    return %have : i1
  }

  // This CPU's attached frames back to their classes (heap_drain_tick, in
  // interrupt context): skipped when the interrupted code has preemption
  // disabled, as every pool operation does (it may be inside one).
  func.func @mesh_detach_cpu() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nc = layout.constant @MESH_CLASSES
    %pcp = work.percpu_ref @percpu::@preempt_count
    %pc = llvm.load %pcp : !llvm.ptr -> i64
    %busy = arith.cmpi ne, %pc, %c0 : i64
    scf.if %busy {
    } else {
    llvm.call @preempt_disable() : () -> ()
    %cpu = llvm.call @cpu_id() : () -> i64
    scf.for %c = %c0 to %nc step %c1 : i64 {
      %at = func.call @attach_of(%cpu, %c) : (i64, i64) -> !llvm.ptr
      %f = layout.load %at, @mesh_attach::@frame : !llvm.ptr -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %has = llvm.icmp "ne" %f, %z : !llvm.ptr
      scf.if %has {
        %cp = func.call @class_of(%c) : (i64) -> !llvm.ptr
        func.call @clock(%cp) : (!llvm.ptr) -> ()
        func.call @detach(%at) : (!llvm.ptr) -> ()
        func.call @cunlock(%cp) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @preempt_enable() : () -> ()
    }
    return
  }

  //===-- allocation --------------------------------------------------------===//

  func.func @mesh_alloc(%n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nc = layout.constant @MESH_CLASSES
    // Smallest class holding n.
    %cls = scf.for %c = %c0 to %nc step %c1 iter_args(%acc = %nc) -> (i64) : i64 {
      %s = func.call @class_size(%c) : (i64) -> i64
      %fits = arith.cmpi uge, %s, %n : i64
      %open = arith.cmpi eq, %acc, %nc : i64
      %t = arith.andi %fits, %open : i1
      %v = arith.select %t, %c, %acc : i64
      scf.yield %v : i64
    }
    %ok = arith.cmpi ult, %cls, %nc : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      func.call @ensure_setup() : () -> ()
      %size = func.call @class_size(%cls) : (i64) -> i64
      llvm.call @preempt_disable() : () -> ()
      %cpu = llvm.call @cpu_id() : () -> i64
      %at = func.call @attach_of(%cpu, %cls) : (i64, i64) -> !llvm.ptr
      %left0 = layout.load %at, @mesh_attach::@left : !llvm.ptr -> i64
      %dry = arith.cmpi eq, %left0, %c0 : i64
      scf.if %dry {
        %g = func.call @refill(%at, %cls, %cpu) : (!llvm.ptr, i64, i64) -> i1
      }
      %left = layout.load %at, @mesh_attach::@left : !llvm.ptr -> i64
      %have = arith.cmpi ne, %left, %c0 : i64
      %p = scf.if %have -> (!llvm.ptr) {
        %f = layout.load %at, @mesh_attach::@frame : !llvm.ptr -> !llvm.ptr
        %l1 = arith.subi %left, %c1 : i64
        layout.store %l1, %at, @mesh_attach::@left : i64, !llvm.ptr
        %s8 = layout.load %at, @mesh_attach::@vec[%l1] : !llvm.ptr -> i8
        %s = arith.extui %s8 : i8 to i64
        %w = arith.shrui %s, %c6 : i64
        %b = arith.andi %s, %c63 : i64
        %m = arith.shli %c1, %b : i64
        %bp = func.call @bits_at(%f, %w) : (!llvm.ptr, i64) -> !llvm.ptr
        %o1 = llvm.atomicrmw _or %bp, %m acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %lp = layout.addr %f, @mesh_frame::@live : !llvm.ptr
        %o2 = llvm.atomicrmw add %lp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %c2 = arith.constant 2 : i64
        func.call @count_add(%c2, %c1) : (i64, i64) -> ()
        %v0 = layout.load %f, @mesh_frame::@alias[%c0] : !llvm.ptr -> i64
        %va = func.call @span_va(%v0) : (i64) -> i64
        %off = arith.muli %s, %size : i64
        %a = arith.addi %va, %off : i64
        %pp = llvm.inttoptr %a : i64 to !llvm.ptr
        scf.yield %pp : !llvm.ptr
      } else {
        scf.yield %z : !llvm.ptr
      }
      llvm.call @preempt_enable() : () -> ()
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @mesh_free(%p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c63 = arith.constant 63 : i64
    %c4095 = arith.constant 4095 : i64
    %neg = arith.constant -1 : i64
    %t = arith.constant true
    %a = llvm.ptrtoint %p : !llvm.ptr to i64
    %base = layout.constant @MESH_BASE
    %rel = arith.subi %a, %base : i64
    %v = arith.shrui %rel, %c12 : i64
    %off = arith.andi %a, %c4095 : i64
    %ncls = layout.constant @MESH_CLASSES
    %cpp = func.call @span_cls_at(%v) : (i64) -> !llvm.ptr
    %c8 = llvm.load %cpp : !llvm.ptr -> i8
    %cls0 = arith.extui %c8 : i8 to i64
    %clsok = arith.cmpi ult, %cls0, %ncls : i64
    %cls = arith.select %clsok, %cls0, %c0 : i64
    %cp = func.call @class_of(%cls) : (i64) -> !llvm.ptr
    func.call @clock(%cp) : (!llvm.ptr) -> ()
    %sp = func.call @span_slot(%v) : (i64) -> !llvm.ptr
    %fi = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %tag = arith.andi %fi, %c1 : i64
    %spanfree = arith.cmpi ne, %tag, %c0 : i64
    %nullf = arith.cmpi eq, %fi, %c0 : i64
    %nof = arith.ori %spanfree, %nullf : i1
    %f = llvm.inttoptr %fi : i64 to !llvm.ptr
    %bad0 = scf.if %nof -> (i1) {
      scf.yield %t : i1
    } else {
      %fcls = layout.load %f, @mesh_frame::@cls : !llvm.ptr -> i64
      %samecls = arith.cmpi eq, %fcls, %cls : i64
      %size = func.call @class_size(%cls) : (i64) -> i64
      %cap = func.call @slots_of(%cls) : (i64) -> i64
      %s = arith.divui %off, %size : i64
      %exact0 = arith.muli %s, %size : i64
      %exact = arith.cmpi eq, %exact0, %off : i64
      %inr = arith.cmpi ult, %s, %cap : i64
      %w = arith.shrui %s, %c6 : i64
      %b = arith.andi %s, %c63 : i64
      %ws = arith.minui %w, %c3 : i64
      %bp = func.call @bits_at(%f, %ws) : (!llvm.ptr, i64) -> !llvm.ptr
      %word = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %m = arith.shli %c1, %b : i64
      %x = arith.andi %word, %m : i64
      %set = arith.cmpi ne, %x, %c0 : i64
      %g0 = arith.andi %exact, %inr : i1
      %g1 = arith.andi %g0, %set : i1
      %good = arith.andi %g1, %samecls : i1
      scf.if %good {
        %nm = arith.xori %m, %neg : i64
        %o1 = llvm.atomicrmw _and %bp, %nm acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %lp = layout.addr %f, @mesh_frame::@live : !llvm.ptr
        %live = llvm.atomicrmw sub %lp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %live1 = arith.subi %live, %c1 : i64
        %c2 = arith.constant 2 : i64
        func.call @count_add(%c2, %neg) : (i64, i64) -> ()
        // An emptied frame attached to this CPU is detached here (no
        // other CPU touches this CPU's slot: preemption is off).
        %ownp = layout.addr %f, @mesh_frame::@owner : !llvm.ptr
        %own = llvm.load %ownp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %cpu = llvm.call @cpu_id() : () -> i64
        %me = arith.addi %cpu, %c1 : i64
        %mine = arith.cmpi eq, %own, %me : i64
        %empty = arith.cmpi eq, %live1, %c0 : i64
        %drop = arith.andi %mine, %empty : i1
        scf.if %drop {
          %at = func.call @attach_of(%cpu, %cls) : (i64, i64) -> !llvm.ptr
          func.call @detach(%at) : (!llvm.ptr) -> ()
        } else {
          func.call @settle(%f) : (!llvm.ptr) -> ()
        }
      }
      %bad = arith.xori %good, %t : i1
      scf.yield %bad : i1
    }
    func.call @cunlock(%cp) : (!llvm.ptr) -> ()
    scf.if %bad0 {
      %msg = llvm.mlir.addressof @msg_badfree : !llvm.ptr
      llvm.call @r0_panic(%msg, %a) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- meshing -----------------------------------------------------------===//

  // Whether frames a and b have no occupied slot in common.
  func.func private @disjoint(%a: !llvm.ptr, %b: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x = layout.load %a, @mesh_frame::@bits[%i] : !llvm.ptr -> i64
      %y = layout.load %b, @mesh_frame::@bits[%i] : !llvm.ptr -> i64
      %xy = arith.andi %x, %y : i64
      %o = arith.ori %acc, %xy : i64
      scf.yield %o : i64
    }
    %d = arith.cmpi eq, %r, %c0 : i64
    return %d : i1
  }

  // Sets the PTEs of every span of frame f to f's frame with flags fl.
  func.func private @map_spans(%f: !llvm.ptr, %fl: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pa = layout.load %f, @mesh_frame::@pa : !llvm.ptr -> i64
    %na = layout.load %f, @mesh_frame::@nalias : !llvm.ptr -> i64
    scf.for %i = %c0 to %na step %c1 : i64 {
      %v = layout.load %f, @mesh_frame::@alias[%i] : !llvm.ptr -> i64
      func.call @set_pte(%v, %pa, %fl) : (i64, i64, i64) -> ()
    }
    return
  }

  // Copies the live objects of src into dst at the same offsets and moves
  // src's spans onto dst (spans read-only, TLBs flushed; class lock held,
  // the pool lock taken to unlink src).
  func.func private @merge_into(%dst: !llvm.ptr, %src: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %cls = layout.load %src, @mesh_frame::@cls : !llvm.ptr -> i64
    %size = func.call @class_size(%cls) : (i64) -> i64
    %cap = func.call @slots_of(%cls) : (i64) -> i64
    %dpa = layout.load %dst, @mesh_frame::@pa : !llvm.ptr -> i64
    %spa = layout.load %src, @mesh_frame::@pa : !llvm.ptr -> i64
    scf.for %s = %c0 to %cap step %c1 : i64 {
      %w = arith.shrui %s, %c6 : i64
      %b = arith.andi %s, %c63 : i64
      %bp = func.call @bits_at(%src, %w) : (!llvm.ptr, i64) -> !llvm.ptr
      %word = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %m = arith.shli %c1, %b : i64
      %x = arith.andi %word, %m : i64
      %live = arith.cmpi ne, %x, %c0 : i64
      scf.if %live {
        %off = arith.muli %s, %size : i64
        %da = arith.addi %dpa, %off : i64
        %sa = arith.addi %spa, %off : i64
        %dp = llvm.inttoptr %da : i64 to !llvm.ptr
        %sp = llvm.inttoptr %sa : i64 to !llvm.ptr
        %r = llvm.call @memcpy(%dp, %sp, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    }
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %yp = func.call @bits_at(%src, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %y = llvm.load %yp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %xp = func.call @bits_at(%dst, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %o = llvm.atomicrmw _or %xp, %y acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    }
    %sl = func.call @live_of(%src) : (!llvm.ptr) -> i64
    %dlp = layout.addr %dst, @mesh_frame::@live : !llvm.ptr
    %o2 = llvm.atomicrmw add %dlp, %sl acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %dn = layout.load %dst, @mesh_frame::@nalias : !llvm.ptr -> i64
    %sn = layout.load %src, @mesh_frame::@nalias : !llvm.ptr -> i64
    %di = llvm.ptrtoint %dst : !llvm.ptr to i64
    %rw = arith.constant 3 : i64
    scf.for %i = %c0 to %sn step %c1 : i64 {
      %v = layout.load %src, @mesh_frame::@alias[%i] : !llvm.ptr -> i64
      %k = arith.addi %dn, %i : i64
      layout.store %v, %dst, @mesh_frame::@alias[%k] : i64, !llvm.ptr
      %sp = func.call @span_slot(%v) : (i64) -> !llvm.ptr
      llvm.store %di, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      func.call @set_pte(%v, %dpa, %rw) : (i64, i64, i64) -> ()
    }
    %tn = arith.addi %dn, %sn : i64
    layout.store %tn, %dst, @mesh_frame::@nalias : i64, !llvm.ptr
    func.call @glock() : () -> ()
    %san = layout.addr %src, @mesh_frame::@all : !llvm.ptr
    llvm.call @il_remove(%san) : (!llvm.ptr) -> ()
    func.call @gunlock() : () -> ()
    %cp = func.call @class_of(%cls) : (i64) -> !llvm.ptr
    %fr0 = layout.load %cp, @mesh_class::@frames : !llvm.ptr -> i64
    %fr1 = arith.subi %fr0, %c1 : i64
    layout.store %fr1, %cp, @mesh_class::@frames : i64, !llvm.ptr
    return
  }

  // Pair k of class cls in @pairs: (dst slot, src slot).
  func.func private @pair_at(%cls: i64, %k: i64, %which: i64) -> !llvm.ptr {
    %c2 = arith.constant 2 : i64
    %batch = layout.constant @MESH_BATCH
    %g = llvm.mlir.addressof @pairs : !llvm.ptr
    %row = arith.muli %cls, %batch : i64
    %i = arith.addi %row, %k : i64
    %j0 = arith.muli %i, %c2 : i64
    %j = arith.addi %j0, %which : i64
    %p = llvm.getelementptr %g[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @npairs_at(%cls: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @npairs : !llvm.ptr
    %p = llvm.getelementptr %g[%cls] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Candidate search of class cls under its lock: SplitMesher over at most
  // MESH_CANDIDATES listed frames at most half full; up to MESH_BATCH
  // pairs go to @pairs, both frames taken off the list and MESHING.
  func.func private @select_class(%cls: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %maxc = layout.constant @MESH_CANDIDATES
    %maxa = layout.constant @MESH_MAX_ALIAS
    %batch = layout.constant @MESH_BATCH
    %meshing = layout.constant @MESH_MESHING
    %cap = func.call @slots_of(%cls) : (i64) -> i64
    %cp = func.call @class_of(%cls) : (i64) -> !llvm.ptr
    %head = layout.addr %cp, @mesh_class::@partial : !llvm.ptr
    %cand = llvm.alloca %maxc x !llvm.ptr : (i64) -> !llvm.ptr
    %rng = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %rng : i64, !llvm.ptr
    func.call @clock(%cp) : (!llvm.ptr) -> ()
    %first = llvm.call @il_first(%head) : (!llvm.ptr) -> !llvm.ptr
    %got:2 = scf.while (%nd = %first, %k = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %some = llvm.icmp "ne" %nd, %z : !llvm.ptr
      %room = arith.cmpi ult, %k, %maxc : i64
      %go = arith.andi %some, %room : i1
      scf.condition(%go) %nd, %k : !llvm.ptr, i64
    } do {
    ^bb0(%nd: !llvm.ptr, %k: i64):
      %f = func.call @frame_of_link(%nd) : (!llvm.ptr) -> !llvm.ptr
      %live = func.call @live_of(%f) : (!llvm.ptr) -> i64
      %na = layout.load %f, @mesh_frame::@nalias : !llvm.ptr -> i64
      %st = layout.load %f, @mesh_frame::@state : !llvm.ptr -> i64
      %idle = arith.cmpi eq, %st, %c0 : i64
      %l2 = arith.muli %live, %c2 : i64
      %sparse = arith.cmpi ule, %l2, %cap : i64
      %fewa = arith.cmpi ult, %na, %maxa : i64
      %ok0 = arith.andi %sparse, %fewa : i1
      %ok = arith.andi %ok0, %idle : i1
      %k1 = scf.if %ok -> (i64) {
        %slot = llvm.getelementptr %cand[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %f, %slot : !llvm.ptr, !llvm.ptr
        %kk = arith.addi %k, %c1 : i64
        scf.yield %kk : i64
      } else {
        scf.yield %k : i64
      }
      %next = llvm.call @il_next(%head, %nd) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %next, %k1 : !llvm.ptr, i64
    }
    // Fisher-Yates shuffle.
    scf.for %i0 = %c1 to %got#1 step %c1 : i64 {
      %i = arith.subi %got#1, %i0 : i64
      %r = func.call @xs(%rng) : (!llvm.ptr) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %j = arith.remui %r, %i1 : i64
      %pi = llvm.getelementptr %cand[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %pj = llvm.getelementptr %cand[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %a = llvm.load %pi : !llvm.ptr -> !llvm.ptr
      %b = llvm.load %pj : !llvm.ptr -> !llvm.ptr
      llvm.store %b, %pi : !llvm.ptr, !llvm.ptr
      llvm.store %a, %pj : !llvm.ptr, !llvm.ptr
    }
    %half = arith.divui %got#1, %c2 : i64
    %used = llvm.alloca %maxc x i8 : (i64) -> !llvm.ptr
    %z8 = arith.constant 0 : i8
    %one8 = arith.constant 1 : i8
    scf.for %i = %c0 to %got#1 step %c1 : i64 {
      %p = llvm.getelementptr %used[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %z8, %p : i8, !llvm.ptr
    }
    %np = scf.for %t = %c0 to %c8 step %c1 iter_args(%cnt = %c0) -> (i64) : i64 {
      %inner = scf.for %i = %c0 to %half step %c1 iter_args(%cnt2 = %cnt) -> (i64) : i64 {
        %j0 = arith.addi %i, %t : i64
        %hm = arith.maxui %half, %c1 : i64
        %j1 = arith.remui %j0, %hm : i64
        %j = arith.addi %half, %j1 : i64
        %ui = llvm.getelementptr %used[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %uj = llvm.getelementptr %used[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %vi = llvm.load %ui : !llvm.ptr -> i8
        %vj = llvm.load %uj : !llvm.ptr -> i8
        %fi = arith.cmpi eq, %vi, %z8 : i8
        %fj = arith.cmpi eq, %vj, %z8 : i8
        %room = arith.cmpi ult, %cnt2, %batch : i64
        %f0 = arith.andi %fi, %fj : i1
        %try = arith.andi %f0, %room : i1
        %nc = scf.if %try -> (i64) {
          %pa = llvm.getelementptr %cand[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %pb = llvm.getelementptr %cand[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %a = llvm.load %pa : !llvm.ptr -> !llvm.ptr
          %b = llvm.load %pb : !llvm.ptr -> !llvm.ptr
          %na = layout.load %a, @mesh_frame::@nalias : !llvm.ptr -> i64
          %nb = layout.load %b, @mesh_frame::@nalias : !llvm.ptr -> i64
          %ns = arith.addi %na, %nb : i64
          %fit = arith.cmpi ule, %ns, %maxa : i64
          %dj = func.call @disjoint(%a, %b) : (!llvm.ptr, !llvm.ptr) -> i1
          %mesh = arith.andi %fit, %dj : i1
          %c3 = scf.if %mesh -> (i64) {
            llvm.store %one8, %ui : i8, !llvm.ptr
            llvm.store %one8, %uj : i8, !llvm.ptr
            %c0p = arith.constant 0 : i64
            %c1p = arith.constant 1 : i64
            %pp = func.call @pair_at(%cls, %cnt2, %c0p) : (i64, i64, i64) -> !llvm.ptr
            %pq = func.call @pair_at(%cls, %cnt2, %c1p) : (i64, i64, i64) -> !llvm.ptr
            llvm.store %a, %pp : !llvm.ptr, !llvm.ptr
            llvm.store %b, %pq : !llvm.ptr, !llvm.ptr
            %sa = layout.addr %a, @mesh_frame::@state : !llvm.ptr
            %sb = layout.addr %b, @mesh_frame::@state : !llvm.ptr
            llvm.store %meshing, %sa atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            llvm.store %meshing, %sb atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            %la = layout.addr %a, @mesh_frame::@link : !llvm.ptr
            %lb = layout.addr %b, @mesh_frame::@link : !llvm.ptr
            llvm.call @il_remove(%la) : (!llvm.ptr) -> ()
            llvm.call @il_remove(%lb) : (!llvm.ptr) -> ()
            %c4 = arith.addi %cnt2, %c1 : i64
            scf.yield %c4 : i64
          } else {
            scf.yield %cnt2 : i64
          }
          scf.yield %c3 : i64
        } else {
          scf.yield %cnt2 : i64
        }
        scf.yield %nc : i64
      }
      scf.yield %inner : i64
    }
    func.call @cunlock(%cp) : (!llvm.ptr) -> ()
    %npp = func.call @npairs_at(%cls) : (i64) -> !llvm.ptr
    llvm.store %np, %npp : i64, !llvm.ptr
    return
  }

  // Meshes class cls's selected pairs (read-only window open): copies and
  // remaps under its lock.
  func.func private @merge_class(%cls: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %npp = func.call @npairs_at(%cls) : (i64) -> !llvm.ptr
    %np = llvm.load %npp : !llvm.ptr -> i64
    %some = arith.cmpi ne, %np, %c0 : i64
    scf.if %some {
      %cp = func.call @class_of(%cls) : (i64) -> !llvm.ptr
      func.call @clock(%cp) : (!llvm.ptr) -> ()
      scf.for %k = %c0 to %np step %c1 : i64 {
        %pp = func.call @pair_at(%cls, %k, %c0) : (i64, i64, i64) -> !llvm.ptr
        %pq = func.call @pair_at(%cls, %k, %c1) : (i64, i64, i64) -> !llvm.ptr
        %dst = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        %src = llvm.load %pq : !llvm.ptr -> !llvm.ptr
        func.call @merge_into(%dst, %src) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      func.call @cunlock(%cp) : (!llvm.ptr) -> ()
    }
    return
  }

  // Ends class cls's batch (window closed): destinations back to their
  // class (settle), sources freed.
  func.func private @finish_class(%cls: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %npp = func.call @npairs_at(%cls) : (i64) -> !llvm.ptr
    %np = llvm.load %npp : !llvm.ptr -> i64
    %some = arith.cmpi ne, %np, %c0 : i64
    scf.if %some {
      %cp = func.call @class_of(%cls) : (i64) -> !llvm.ptr
      func.call @clock(%cp) : (!llvm.ptr) -> ()
      scf.for %k = %c0 to %np step %c1 : i64 {
        %pp = func.call @pair_at(%cls, %k, %c0) : (i64, i64, i64) -> !llvm.ptr
        %dst = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        %sd = layout.addr %dst, @mesh_frame::@state : !llvm.ptr
        llvm.store %c0, %sd atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        func.call @settle(%dst) : (!llvm.ptr) -> ()
      }
      func.call @cunlock(%cp) : (!llvm.ptr) -> ()
      scf.for %k = %c0 to %np step %c1 : i64 {
        %pq = func.call @pair_at(%cls, %k, %c1) : (i64, i64, i64) -> !llvm.ptr
        %src = llvm.load %pq : !llvm.ptr -> !llvm.ptr
        %pa = layout.load %src, @mesh_frame::@pa : !llvm.ptr -> i64
        %pg = llvm.inttoptr %pa : i64 to !llvm.ptr
        llvm.call @phys_free(%pg) : (!llvm.ptr) -> ()
        llvm.call @free(%src) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Meshing and relocation exclusion (@busy): try once / wait.
  func.func private @busy_try() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @busy : !llvm.ptr
    %pair = llvm.cmpxchg %g, %c0, %c1 acq_rel monotonic : !llvm.ptr, i64
    %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
    return %ok : i1
  }
  func.func private @busy_end() {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @busy : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Runs body(cls) for every class: as parallel tasks from
  // MESH_PAR_FRAMES frames on when the caller may block, else inline.
  func.func private @each_class(%which: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nc = layout.constant @MESH_CLASSES
    %g = llvm.mlir.addressof @counts : !llvm.ptr
    %fr = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %min = layout.constant @MESH_PAR_FRAMES
    %many = arith.cmpi uge, %fr, %min : i64
    %may = llvm.call @sched_may_block() : () -> i1
    %par = arith.andi %many, %may : i1
    %sel = arith.cmpi eq, %which, %c0 : i64
    scf.if %par {
      work.parallel_for %c0 to %nc grain %c1 {
      ^bb0(%c: i64):
        scf.if %sel {
          func.call @select_class(%c) : (i64) -> ()
        } else {
          func.call @merge_class(%c) : (i64) -> ()
        }
        work.parallel_yield
      }
    } else {
      scf.for %c = %c0 to %nc step %c1 : i64 {
        scf.if %sel {
          func.call @select_class(%c) : (i64) -> ()
        } else {
          func.call @merge_class(%c) : (i64) -> ()
        }
      }
    }
    return
  }

  // One meshing pass over every class (header): parallel candidate
  // search, one read-only window for all pairs, two shootdowns.  Returns
  // the frames freed (0 while a relocation batch runs).
  func.func @mesh_compact() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nc = layout.constant @MESH_CLASSES
    %mine = func.call @busy_try() : () -> i1
    %r = scf.if %mine -> (i64) {
      %c0s = arith.constant 0 : i64
      func.call @each_class(%c0s) : (i64) -> ()
      %total = scf.for %c = %c0 to %nc step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %npp = func.call @npairs_at(%c) : (i64) -> !llvm.ptr
        %np = llvm.load %npp : !llvm.ptr -> i64
        %a = arith.addi %acc, %np : i64
        scf.yield %a : i64
      }
      %any = arith.cmpi ugt, %total, %c0 : i64
      scf.if %any {
        %mg = llvm.mlir.addressof @meshing : !llvm.ptr
        llvm.store %c1, %mg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %ro = arith.constant 1 : i64
        scf.for %c = %c0 to %nc step %c1 : i64 {
          %npp = func.call @npairs_at(%c) : (i64) -> !llvm.ptr
          %np = llvm.load %npp : !llvm.ptr -> i64
          scf.for %k = %c0 to %np step %c1 : i64 {
            %pq = func.call @pair_at(%c, %k, %c1) : (i64, i64, i64) -> !llvm.ptr
            %src = llvm.load %pq : !llvm.ptr -> !llvm.ptr
            func.call @map_spans(%src, %ro) : (!llvm.ptr, i64) -> ()
          }
        }
        llvm.call @tlb_shootdown() : () -> ()
        func.call @each_class(%c1) : (i64) -> ()
        llvm.call @tlb_shootdown() : () -> ()
        llvm.store %c0, %mg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        scf.for %c = %c0 to %nc step %c1 : i64 {
          func.call @finish_class(%c) : (i64) -> ()
        }
        %c3i = arith.constant 3 : i64
        func.call @count_add(%c3i, %total) : (i64, i64) -> ()
        %nn = arith.subi %c0, %total : i64
        func.call @count_add(%c0, %nn) : (i64, i64) -> ()
      }
      func.call @busy_end() : () -> ()
      scf.yield %total : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Memory-pressure shrinker: one meshing pass; pages freed.
  func.func private @mesh_shrink(%ctx: !llvm.ptr, %level: i64) -> i64 {
    %n = func.call @mesh_compact() : () -> i64
    return %n : i64
  }

  //===-- relocation (mm/phys.mlir batch relocator) ------------------------===//

  // Index of pa in the ascending olds[0, n), or -1.
  func.func private @find_pa(%olds: !llvm.ptr, %n: i64, %pa: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %r:3 = scf.while (%lo = %c0, %hi = %n, %res = %neg) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %lo, %hi : i64
      %open = arith.cmpi eq, %res, %neg : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %lo, %hi, %res : i64, i64, i64
    } do {
    ^bb0(%lo: i64, %hi: i64, %res: i64):
      %s = arith.addi %lo, %hi : i64
      %mid = arith.shrui %s, %c1 : i64
      %p = llvm.getelementptr %olds[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %v, %pa : i64
      %lt = arith.cmpi ult, %v, %pa : i64
      %m1 = arith.addi %mid, %c1 : i64
      %lo1 = arith.select %lt, %m1, %lo : i64
      %hi1 = arith.select %lt, %hi, %mid : i64
      %res1 = arith.select %eq, %mid, %res : i64
      scf.yield %lo1, %hi1, %res1 : i64, i64, i64
    }
    return %r#2 : i64
  }

  // Relocator prepare: the frames at olds[0, n) (ascending) are found in
  // one pass over every frame, marked MOVING and their spans made
  // read-only (the caller flushes once for the batch); st[i] = 0 found, 1
  // gone (released meanwhile).  Holds @busy until mesh_done.  Returns 0 or
  // -ENOMEM (nothing changed).
  func.func private @mesh_prepare(%ctx: !llvm.ptr, %olds: !llvm.ptr, %n: i64, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    scf.while : () -> () {
      %ok = func.call @busy_try() : () -> i1
      %t = arith.constant true
      %wait = arith.xori %ok, %t : i1
      scf.if %wait {
        llvm.call @tlb_poll() : () -> ()
        native.pause
      }
      scf.condition(%wait)
    } do {
      scf.yield
    }
    %bytes = arith.muli %n, %c8 : i64
    %fr = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %fr, %z : !llvm.ptr
    %r = scf.if %oom -> (i64) {
      func.call @busy_end() : () -> ()
      scf.yield %enomem : i64
    } else {
      %mg0 = llvm.mlir.addressof @moving : !llvm.ptr
      llvm.store %fr, %mg0 : !llvm.ptr, !llvm.ptr
      %mn = llvm.mlir.addressof @moving_n : !llvm.ptr
      llvm.store %n, %mn : i64, !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %sp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %c1, %sp : i64, !llvm.ptr
      }
      %moving = layout.constant @MESH_MOVING
      func.call @glock() : () -> ()
      %ag = llvm.mlir.addressof @all_frames : !llvm.ptr
      %first = llvm.call @il_first(%ag) : (!llvm.ptr) -> !llvm.ptr
      %e = scf.while (%nd = %first) : (!llvm.ptr) -> !llvm.ptr {
        %some = llvm.icmp "ne" %nd, %z : !llvm.ptr
        scf.condition(%some) %nd : !llvm.ptr
      } do {
      ^bb0(%nd: !llvm.ptr):
        %f = func.call @frame_of_all(%nd) : (!llvm.ptr) -> !llvm.ptr
        %pa = layout.load %f, @mesh_frame::@pa : !llvm.ptr -> i64
        %i = func.call @find_pa(%olds, %n, %pa) : (!llvm.ptr, i64, i64) -> i64
        %hit = arith.cmpi sge, %i, %c0 : i64
        scf.if %hit {
          %stp = layout.addr %f, @mesh_frame::@state : !llvm.ptr
          %pair = llvm.cmpxchg %stp, %c0, %moving acq_rel monotonic : !llvm.ptr, i64
          %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
          scf.if %ok {
            %fp = llvm.getelementptr %fr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            llvm.store %f, %fp : !llvm.ptr, !llvm.ptr
            %sp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %c0, %sp : i64, !llvm.ptr
          }
        }
        %next = llvm.call @il_next(%ag, %nd) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
        scf.yield %next : !llvm.ptr
      }
      func.call @gunlock() : () -> ()
      %mgg = llvm.mlir.addressof @meshing : !llvm.ptr
      llvm.store %c1, %mgg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %ro = arith.constant 1 : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %fp = llvm.getelementptr %fr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %f = llvm.load %fp : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %f, %z : !llvm.ptr
        scf.if %has {
          func.call @map_spans(%f, %ro) : (!llvm.ptr, i64) -> ()
        }
      }
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Relocator commit: batch frame i now lives at new_pa (copied by the
  // caller while read-only): its spans are remapped there.
  func.func private @mesh_commit(%ctx: !llvm.ptr, %i: i64, %new: i64) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %mg0 = llvm.mlir.addressof @moving : !llvm.ptr
    %fr = llvm.load %mg0 : !llvm.ptr -> !llvm.ptr
    %fp = llvm.getelementptr %fr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %f = llvm.load %fp : !llvm.ptr -> !llvm.ptr
    %cls = layout.load %f, @mesh_frame::@cls : !llvm.ptr -> i64
    %cp = func.call @class_of(%cls) : (i64) -> !llvm.ptr
    func.call @clock(%cp) : (!llvm.ptr) -> ()
    layout.store %new, %f, @mesh_frame::@pa : i64, !llvm.ptr
    %rw = arith.constant 3 : i64
    func.call @map_spans(%f, %rw) : (!llvm.ptr, i64) -> ()
    func.call @cunlock(%cp) : (!llvm.ptr) -> ()
    func.call @count_add(%c4, %c1) : (i64, i64) -> ()
    return
  }

  // Relocator done (after the caller's second flush): the window closes,
  // every batch frame goes back to IDLE (released if it emptied
  // meanwhile), @busy ends.
  func.func private @mesh_done(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %mgg = llvm.mlir.addressof @meshing : !llvm.ptr
    llvm.store %c0, %mgg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %mg0 = llvm.mlir.addressof @moving : !llvm.ptr
    %fr = llvm.load %mg0 : !llvm.ptr -> !llvm.ptr
    %mn = llvm.mlir.addressof @moving_n : !llvm.ptr
    %n = llvm.load %mn : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %fp = llvm.getelementptr %fr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %f = llvm.load %fp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %f, %z : !llvm.ptr
      scf.if %has {
        %cls = layout.load %f, @mesh_frame::@cls : !llvm.ptr -> i64
        %cp = func.call @class_of(%cls) : (i64) -> !llvm.ptr
        func.call @clock(%cp) : (!llvm.ptr) -> ()
        %stp = layout.addr %f, @mesh_frame::@state : !llvm.ptr
        llvm.store %c0, %stp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        func.call @settle(%f) : (!llvm.ptr) -> ()
        func.call @cunlock(%cp) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @free(%fr) : (!llvm.ptr) -> ()
    llvm.store %z, %mg0 : !llvm.ptr, !llvm.ptr
    func.call @busy_end() : () -> ()
    return
  }

  // Page-fault hook (interrupts off): a fault in the pool's region while
  // a batch holds spans read-only waits for the batch, acknowledging its
  // shootdowns, and asks for a retry.  False for any other fault.
  func.func @mesh_fault(%addr: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %base = layout.constant @MESH_BASE
    %pages = layout.constant @MESH_PAGES
    %bytes = arith.shli %pages, %c12 : i64
    %off = arith.subi %addr, %base : i64
    %ge = arith.cmpi uge, %addr, %base : i64
    %lt = arith.cmpi ult, %off, %bytes : i64
    %inr = arith.andi %ge, %lt : i1
    %mg = llvm.mlir.addressof @meshing : !llvm.ptr
    %m = llvm.load %mg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %busy = arith.cmpi ne, %m, %c0 : i64
    %wait = arith.andi %inr, %busy : i1
    scf.if %wait {
      scf.while : () -> () {
        llvm.call @tlb_poll() : () -> ()
        native.pause
        %v = llvm.load %mg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %still = arith.cmpi ne, %v, %c0 : i64
        scf.condition(%still)
      } do {
        scf.yield
      }
      llvm.call @tlb_poll() : () -> ()
    }
    return %wait : i1
  }

  func.func @mesh_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %einval = arith.constant -22 : i64
    %nc = layout.constant @MESH_CLASSES
    %ok = arith.cmpi ule, %k, %c5 : i64
    %cls = arith.subi %k, %c6 : i64
    %bycls = arith.cmpi ult, %cls, %nc : i64
    %r = scf.if %ok -> (i64) {
      %g = llvm.mlir.addressof @counts : !llvm.ptr
      %is5 = arith.cmpi eq, %k, %c5 : i64
      %v = scf.if %is5 -> (i64) {
        %pf = llvm.getelementptr %g[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ps = llvm.getelementptr %g[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %f = llvm.load %pf atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %s = llvm.load %ps atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %d = arith.subi %s, %f : i64
        %b = arith.shli %d, %c12 : i64
        scf.yield %b : i64
      } else {
        %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    } else {
      %w = scf.if %bycls -> (i64) {
        %cp = func.call @class_of(%cls) : (i64) -> !llvm.ptr
        %f = layout.load %cp, @mesh_class::@frames atomic monotonic : !llvm.ptr -> i64
        scf.yield %f : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %w : i64
    }
    return %r : i64
  }
}
