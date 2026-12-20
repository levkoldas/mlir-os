// IOVA arenas: allocation of I/O virtual address ranges for DMA domains
// (io/dma.mlir).  An arena hands out ranges of abstract units (the domain's
// translation granule, normally 4 KiB pages) from [base, end).
//
// Arena layer: the vmem resource allocator of Bonwick and Adams, "Magazines
// and Vmem: Extending the Slab Allocator to Many CPUs and Arbitrary
// Resources", USENIX ATC 2001, §4.  Segments tile the span in address
// order (boundary tags: a doubly-linked address list); free segments sit on
// 64 power-of-two free lists, list k holding sizes in [2^k, 2^(k+1)); an
// allocated segment is found again through a hash table keyed by its start.
//   - alloc(n, align, phase): instant fit (§4.4) takes the head of the first
//     non-empty list k >= ceil(log2(n + align - 1)), whose every segment is
//     large enough to hold an aligned run; when none exists the lists
//     floor(log2 n) .. that k - 1 are searched first-fit, so an allocation
//     fails only when no free segment can hold the run.  The result is the
//     first unit s of the segment with s = phase (mod align); the leading
//     and trailing remainders stay free.
//   - free(start, n): the hash finds the segment (its size must be n), it
//     coalesces with free address neighbours and goes back on its list.
//   - reserve(start, n): every free unit in the range becomes reserved
//     (never allocated, never freed): MSI windows, RMRRs, device-specific
//     reserved regions.
// Complexity: alloc O(1) instant fit (a scan of at most 64 list heads),
// O(segments on the lower lists) on the first-fit fallback; free O(1)
// expected (hash lookup, two neighbour merges); reserve and find
// O(segments).  Space: 56 B per segment, 8 B per hash bucket (the table
// doubles when it holds twice as many segments as buckets).
//
// Cache layer (per-CPU IOVA caching, Peleg, Morrison, Serebrin and Tsafrir,
// "Utilizing the IOMMU Scalably", USENIX ATC 2015, merged as the Linux
// iova rcache), on the shared magazine/depot layer (mm/magazine.mlir,
// Bonwick and Adams §3): iova_alloc_fast / iova_free_fast round n up to a
// power of two 2^k with k <= 5 (up to 32 units) and allocate it
// size-aligned; each class k has, per CPU, a loaded and a previous magazine
// of IOVA_MAG ranges and a depot of at most IOVA_DEPOT full magazines (a
// full magazine beyond that is spilled into the arena).  A CPU allocates
// from its loaded magazine, then the previous one, then a full magazine
// from the depot, and only then one range from the arena.  Larger requests
// go straight to the arena.  When the arena runs out, every cached range is
// returned (iova_drain) and the allocation is retried once.
// Complexity: O(1) per fast allocation and free (a magazine push/pop under
// the CPU's own lock, uncontended except while a drain runs); a depot
// exchange is O(1); a spill of a full magazine is O(IOVA_MAG) arena frees.
//
// Every lock is a spinlock taken with interrupts disabled; lock order:
// CPU cache -> depot -> arena.  Units are arbitrary 64-bit numbers.
//
// API (errors are negative errno values):
//   iova_create(base, end) -> arena | null   units [base, end), base < end
//   iova_destroy(a)                          everything freed
//   iova_alloc(a, n, align, phase) -> start | -EINVAL | -ENOSPC | -ENOMEM
//       align a power of two, phase < align, start = phase (mod align)
//   iova_free(a, start, n) -> 0 | -EINVAL    [start, start + n) must be one
//       allocated range
//   iova_reserve(a, start, n) -> 0 | -EBUSY | -ENOMEM  (-EBUSY: overlaps an
//       allocated range)
//   iova_alloc_fast(a, n) -> start | errno   iova_free_fast(a, start, n) -> 0
//       | -EINVAL   (n must match the allocation's n)
//   iova_drain(a) -> ranges returned from the caches
//   iova_find(a, unit) -> 0 free, 1 allocated (or cached), 2 reserved,
//       -ERANGE outside the span
//   iova_free_units(a) -> free units in the arena (cached ranges count as
//       allocated)
//   iova_free_segments(a) -> number of free segments (fragmentation)
//   iova_live() -> arenas created and not yet destroyed
//   (both reported through io/dma.mlir dma_stat keys 17 and 18)
//
// Records: @iova_arena, @iova_seg (allocated segments chain the hash
// through fnext), @iova_cache per CPU (a @mag_pair per class)
// (guest/layout/iova.mlir), and a @mag_depot per class.
module {
  llvm.mlir.global internal @live_arenas(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @cpu_id() -> i64
  llvm.func @mix64(i64) -> i64
  llvm.func @mag_bytes(i64) -> i64
  llvm.func @mag_depot_init(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @mag_get(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
  llvm.func @mag_put(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @mag_pair_drain(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mag_depot_drain(!llvm.ptr) -> i64
  llvm.func @sched_may_block() -> i1

  // floor(log2 x) for x >= 1; ceil(log2 x) for x >= 1.
  func.func private @flog2(%x: i64) -> i64 {
    %c63 = arith.constant 63 : i64
    %z = math.ctlz %x : i64
    %r = arith.subi %c63, %z : i64
    return %r : i64
  }
  func.func private @clog2(%x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %small = arith.cmpi ule, %x, %c1 : i64
    %xm = arith.subi %x, %c1 : i64
    %z = math.ctlz %xm : i64
    %b = arith.subi %c64, %z : i64
    %r = arith.select %small, %c0, %b : i64
    return %r : i64
  }

  //===-- free lists --------------------------------------------------------===//

  func.func private @head_slot(%a: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %p = layout.addr %a, @iova_arena::@lists[%k] : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @fl_insert(%a: !llvm.ptr, %s: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %size = layout.load %s, @iova_seg::@size : !llvm.ptr -> i64
    %k = func.call @flog2(%size) : (i64) -> i64
    %hp = func.call @head_slot(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
    layout.store %null, %s, @iova_seg::@fprev : !llvm.ptr, !llvm.ptr
    layout.store %h, %s, @iova_seg::@fnext : !llvm.ptr, !llvm.ptr
    %hn.z = llvm.mlir.zero : !llvm.ptr
    %hn = llvm.icmp "eq" %h, %hn.z : !llvm.ptr
    scf.if %hn {
    } else {
      layout.store %s, %h, @iova_seg::@fprev : !llvm.ptr, !llvm.ptr
    }
    llvm.store %s, %hp : !llvm.ptr, !llvm.ptr
    %n = layout.load %a, @iova_arena::@free_segs : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %a, @iova_arena::@free_segs : i64, !llvm.ptr
    return
  }

  func.func private @fl_remove(%a: !llvm.ptr, %s: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %size = layout.load %s, @iova_seg::@size : !llvm.ptr -> i64
    %k = func.call @flog2(%size) : (i64) -> i64
    %prev = layout.load %s, @iova_seg::@fprev : !llvm.ptr -> !llvm.ptr
    %next = layout.load %s, @iova_seg::@fnext : !llvm.ptr -> !llvm.ptr
    %pn.z = llvm.mlir.zero : !llvm.ptr
    %pn = llvm.icmp "eq" %prev, %pn.z : !llvm.ptr
    scf.if %pn {
      %hp = func.call @head_slot(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %next, %hp : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %next, %prev, @iova_seg::@fnext : !llvm.ptr, !llvm.ptr
    }
    %nn.z = llvm.mlir.zero : !llvm.ptr
    %nn = llvm.icmp "eq" %next, %nn.z : !llvm.ptr
    scf.if %nn {
    } else {
      layout.store %prev, %next, @iova_seg::@fprev : !llvm.ptr, !llvm.ptr
    }
    %n = layout.load %a, @iova_arena::@free_segs : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %a, @iova_arena::@free_segs : i64, !llvm.ptr
    return
  }

  //===-- hash of allocated segments ----------------------------------------===//

  func.func private @bucket(%a: !llvm.ptr, %start: i64) -> !llvm.ptr {
    %tbl = layout.load %a, @iova_arena::@hash : !llvm.ptr -> !llvm.ptr
    %mask = layout.load %a, @iova_arena::@hash_mask : !llvm.ptr -> i64
    %h = llvm.call @mix64(%start) : (i64) -> i64
    %i = arith.andi %h, %mask : i64
    %p = llvm.getelementptr %tbl[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    return %p : !llvm.ptr
  }

  // Doubles the table when it holds more than two segments per bucket; on
  // allocation failure the chains just grow.
  func.func private @h_grow(%a: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %mask = layout.load %a, @iova_arena::@hash_mask : !llvm.ptr -> i64
    %cnt = layout.load %a, @iova_arena::@hashed : !llvm.ptr -> i64
    %size = arith.addi %mask, %c1 : i64
    %lim = arith.muli %size, %c2 : i64
    %full = arith.cmpi ugt, %cnt, %lim : i64
    scf.if %full {
      %nsize = arith.muli %size, %c2 : i64
      %bytes = arith.muli %nsize, %c8 : i64
      %nt = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %fail.z = llvm.mlir.zero : !llvm.ptr
      %fail = llvm.icmp "eq" %nt, %fail.z : !llvm.ptr
      scf.if %fail {
      } else {
        %old = layout.load %a, @iova_arena::@hash : !llvm.ptr -> !llvm.ptr
        layout.store %nt, %a, @iova_arena::@hash : !llvm.ptr, !llvm.ptr
        %nmask = arith.subi %nsize, %c1 : i64
        layout.store %nmask, %a, @iova_arena::@hash_mask : i64, !llvm.ptr
        scf.for %i = %c0 to %size step %c1 : i64 {
          %bp = llvm.getelementptr %old[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %first = llvm.load %bp : !llvm.ptr -> !llvm.ptr
          %e = scf.while (%s = %first) : (!llvm.ptr) -> !llvm.ptr {
            %sn.z = llvm.mlir.zero : !llvm.ptr
            %sn = llvm.icmp "eq" %s, %sn.z : !llvm.ptr
            %t = arith.constant true
            %more = arith.xori %sn, %t : i1
            scf.condition(%more) %s : !llvm.ptr
          } do {
          ^bb0(%s2: !llvm.ptr):
            %nx = layout.load %s2, @iova_seg::@fnext : !llvm.ptr -> !llvm.ptr
            %st0 = layout.load %s2, @iova_seg::@start : !llvm.ptr -> i64
            %nb = func.call @bucket(%a, %st0) : (!llvm.ptr, i64) -> !llvm.ptr
            %h = llvm.load %nb : !llvm.ptr -> !llvm.ptr
            layout.store %h, %s2, @iova_seg::@fnext : !llvm.ptr, !llvm.ptr
            llvm.store %s2, %nb : !llvm.ptr, !llvm.ptr
            scf.yield %nx : !llvm.ptr
          }
        }
        llvm.call @free(%old) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  func.func private @h_insert(%a: !llvm.ptr, %s: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %start = layout.load %s, @iova_seg::@start : !llvm.ptr -> i64
    %bp = func.call @bucket(%a, %start) : (!llvm.ptr, i64) -> !llvm.ptr
    %h = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    layout.store %h, %s, @iova_seg::@fnext : !llvm.ptr, !llvm.ptr
    llvm.store %s, %bp : !llvm.ptr, !llvm.ptr
    %n = layout.load %a, @iova_arena::@hashed : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %a, @iova_arena::@hashed : i64, !llvm.ptr
    func.call @h_grow(%a) : (!llvm.ptr) -> ()
    return
  }

  // Unhooks and returns the allocated segment starting at `start` when its
  // size is n; null otherwise (nothing changes).
  func.func private @h_take(%a: !llvm.ptr, %start: i64, %n: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %bp = func.call @bucket(%a, %start) : (!llvm.ptr, i64) -> !llvm.ptr
    // Walk with a pointer to the link that points at the current segment.
    %link = scf.while (%l = %bp) : (!llvm.ptr) -> !llvm.ptr {
      %s = llvm.load %l : !llvm.ptr -> !llvm.ptr
      %sn.z = llvm.mlir.zero : !llvm.ptr
      %sn = llvm.icmp "eq" %s, %sn.z : !llvm.ptr
      %hit = scf.if %sn -> (i1) {
        scf.yield %true : i1
      } else {
        %x = layout.load %s, @iova_seg::@start : !llvm.ptr -> i64
        %eq = arith.cmpi eq, %x, %start : i64
        scf.yield %eq : i1
      }
      %go = arith.xori %hit, %true : i1
      scf.condition(%go) %l : !llvm.ptr
    } do {
    ^bb0(%l2: !llvm.ptr):
      %s = llvm.load %l2 : !llvm.ptr -> !llvm.ptr
      %nl = layout.addr %s, @iova_seg::@fnext : !llvm.ptr
      scf.yield %nl : !llvm.ptr
    }
    %s = llvm.load %link : !llvm.ptr -> !llvm.ptr
    %sn.z = llvm.mlir.zero : !llvm.ptr
    %sn = llvm.icmp "eq" %s, %sn.z : !llvm.ptr
    %r = scf.if %sn -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %size = layout.load %s, @iova_seg::@size : !llvm.ptr -> i64
      %same = arith.cmpi eq, %size, %n : i64
      %rr = scf.if %same -> (!llvm.ptr) {
        %nx = layout.load %s, @iova_seg::@fnext : !llvm.ptr -> !llvm.ptr
        llvm.store %nx, %link : !llvm.ptr, !llvm.ptr
        %cnt = layout.load %a, @iova_arena::@hashed : !llvm.ptr -> i64
        %cnt1 = arith.subi %cnt, %c1 : i64
        layout.store %cnt1, %a, @iova_arena::@hashed : i64, !llvm.ptr
        scf.yield %s : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %rr : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  //===-- segments --------------------------------------------------------===//

  func.func private @seg_new(%start: i64, %size: i64, %kind: i64) -> !llvm.ptr {
    %ssz = layout.size @iova_seg
    %s = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %sn.z = llvm.mlir.zero : !llvm.ptr
    %sn = llvm.icmp "eq" %s, %sn.z : !llvm.ptr
    scf.if %sn {
    } else {
      layout.store %start, %s, @iova_seg::@start : i64, !llvm.ptr
      layout.store %size, %s, @iova_seg::@size : i64, !llvm.ptr
      layout.store %kind, %s, @iova_seg::@kind : i64, !llvm.ptr
    }
    return %s : !llvm.ptr
  }

  // Links n into the address list right after s.
  func.func private @link_after(%s: !llvm.ptr, %n: !llvm.ptr) {
    %nx = layout.load %s, @iova_seg::@anext : !llvm.ptr -> !llvm.ptr
    layout.store %s, %n, @iova_seg::@aprev : !llvm.ptr, !llvm.ptr
    layout.store %nx, %n, @iova_seg::@anext : !llvm.ptr, !llvm.ptr
    %nn.z = llvm.mlir.zero : !llvm.ptr
    %nn = llvm.icmp "eq" %nx, %nn.z : !llvm.ptr
    scf.if %nn {
    } else {
      layout.store %n, %nx, @iova_seg::@aprev : !llvm.ptr, !llvm.ptr
    }
    layout.store %n, %s, @iova_seg::@anext : !llvm.ptr, !llvm.ptr
    return
  }

  // Removes s from the address list (its predecessor stays linked).
  func.func private @unlink(%s: !llvm.ptr) {
    %pv = layout.load %s, @iova_seg::@aprev : !llvm.ptr -> !llvm.ptr
    %nx = layout.load %s, @iova_seg::@anext : !llvm.ptr -> !llvm.ptr
    layout.store %nx, %pv, @iova_seg::@anext : !llvm.ptr, !llvm.ptr
    %nn.z = llvm.mlir.zero : !llvm.ptr
    %nn = llvm.icmp "eq" %nx, %nn.z : !llvm.ptr
    scf.if %nn {
    } else {
      layout.store %pv, %nx, @iova_seg::@aprev : !llvm.ptr, !llvm.ptr
    }
    return
  }

  // Carves [st, st + n) of kind `kind` (1 allocated, 2 reserved) out of the
  // free segment s (off its free list, st and n inside it) using the spare
  // segments n1 and n2 for the remainders; unused spares are freed.
  // Returns the carved segment.
  func.func private @carve(%a: !llvm.ptr, %s: !llvm.ptr, %st: i64, %n: i64, %kind: i64, %n1: !llvm.ptr, %n2: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %start = layout.load %s, @iova_seg::@start : !llvm.ptr -> i64
    %size = layout.load %s, @iova_seg::@size : !llvm.ptr -> i64
    %end = arith.addi %start, %size : i64
    %lead = arith.cmpi ugt, %st, %start : i64
    %mid = scf.if %lead -> (!llvm.ptr) {
      %lsz = arith.subi %st, %start : i64
      layout.store %lsz, %s, @iova_seg::@size : i64, !llvm.ptr
      func.call @fl_insert(%a, %s) : (!llvm.ptr, !llvm.ptr) -> ()
      %rsz = arith.subi %end, %st : i64
      layout.store %st, %n1, @iova_seg::@start : i64, !llvm.ptr
      layout.store %rsz, %n1, @iova_seg::@size : i64, !llvm.ptr
      func.call @link_after(%s, %n1) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %n1 : !llvm.ptr
    } else {
      llvm.call @free(%n1) : (!llvm.ptr) -> ()
      scf.yield %s : !llvm.ptr
    }
    %stop = arith.addi %st, %n : i64
    %trail = arith.cmpi ult, %stop, %end : i64
    scf.if %trail {
      %tsz = arith.subi %end, %stop : i64
      layout.store %stop, %n2, @iova_seg::@start : i64, !llvm.ptr
      layout.store %tsz, %n2, @iova_seg::@size : i64, !llvm.ptr
      layout.store %c0, %n2, @iova_seg::@kind : i64, !llvm.ptr
      func.call @link_after(%mid, %n2) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @fl_insert(%a, %n2) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      llvm.call @free(%n2) : (!llvm.ptr) -> ()
    }
    layout.store %n, %mid, @iova_seg::@size : i64, !llvm.ptr
    layout.store %kind, %mid, @iova_seg::@kind : i64, !llvm.ptr
    %free = layout.load %a, @iova_arena::@free_units : !llvm.ptr -> i64
    %free1 = arith.subi %free, %n : i64
    layout.store %free1, %a, @iova_arena::@free_units : i64, !llvm.ptr
    return %mid : !llvm.ptr
  }

  // First unit u >= s with u = phase (mod align) (mask = align - 1).
  func.func private @aligned(%s: i64, %mask: i64, %phase: i64) -> i64 {
    %d0 = arith.subi %phase, %s : i64
    %d = arith.andi %d0, %mask : i64
    %r = arith.addi %s, %d : i64
    return %r : i64
  }

  // True when free segment s holds an aligned run of n units.
  func.func private @fits(%s: !llvm.ptr, %n: i64, %mask: i64, %phase: i64) -> i1 {
    %start = layout.load %s, @iova_seg::@start : !llvm.ptr -> i64
    %size = layout.load %s, @iova_seg::@size : !llvm.ptr -> i64
    %st = func.call @aligned(%start, %mask, %phase) : (i64, i64, i64) -> i64
    %skip = arith.subi %st, %start : i64
    %room = arith.cmpi ult, %skip, %size : i64
    %left = arith.subi %size, %skip : i64
    %enough = arith.cmpi uge, %left, %n : i64
    %r = arith.andi %room, %enough : i1
    return %r : i1
  }

  // Allocation with the arena lock held.
  func.func private @xalloc(%a: !llvm.ptr, %n: i64, %align: i64, %phase: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = layout.constant @IOVA_LISTS
    %enospc = arith.constant -28 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %mask = arith.subi %align, %c1 : i64
    %need = arith.addi %n, %mask : i64
    %q = func.call @clog2(%need) : (i64) -> i64
    // Instant fit: the first non-empty list from q up.
    %inst = scf.while (%k = %q) : (i64) -> i64 {
      %inr = arith.cmpi ult, %k, %c64 : i64
      %empty = scf.if %inr -> (i1) {
        %hp = func.call @head_slot(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        %e.z = llvm.mlir.zero : !llvm.ptr
        %e = llvm.icmp "eq" %h, %e.z : !llvm.ptr
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%empty) %k : i64
    } do {
    ^bb0(%k2: i64):
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %k3 : i64
    }
    %found = arith.cmpi ult, %inst, %c64 : i64
    %cand = scf.if %found -> (!llvm.ptr) {
      %hp = func.call @head_slot(%a, %inst) : (!llvm.ptr, i64) -> !llvm.ptr
      %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      scf.yield %h : !llvm.ptr
    } else {
      // First fit on the lists that may hold a large enough segment.
      %lo = func.call @flog2(%n) : (i64) -> i64
      %hi = arith.minui %q, %c64 : i64
      %ff = scf.for %k = %lo to %hi step %c1 iter_args(%got = %null) -> (!llvm.ptr) : i64 {
        %have.z = llvm.mlir.zero : !llvm.ptr
        %have = llvm.icmp "eq" %got, %have.z : !llvm.ptr
        %look = scf.if %have -> (!llvm.ptr) {
          %hp = func.call @head_slot(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
          %w = scf.while (%s = %h) : (!llvm.ptr) -> !llvm.ptr {
            %sn.z = llvm.mlir.zero : !llvm.ptr
            %sn = llvm.icmp "eq" %s, %sn.z : !llvm.ptr
            %stop = scf.if %sn -> (i1) {
              scf.yield %true : i1
            } else {
              %ok = func.call @fits(%s, %n, %mask, %phase) : (!llvm.ptr, i64, i64, i64) -> i1
              scf.yield %ok : i1
            }
            %go = arith.xori %stop, %true : i1
            scf.condition(%go) %s : !llvm.ptr
          } do {
          ^bb0(%s2: !llvm.ptr):
            %nx = layout.load %s2, @iova_seg::@fnext : !llvm.ptr -> !llvm.ptr
            scf.yield %nx : !llvm.ptr
          }
          scf.yield %w : !llvm.ptr
        } else {
          scf.yield %got : !llvm.ptr
        }
        scf.yield %look : !llvm.ptr
      }
      scf.yield %ff : !llvm.ptr
    }
    %none.z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %cand, %none.z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enospc : i64
    } else {
      %s1 = func.call @seg_new(%c0, %c0, %c0) : (i64, i64, i64) -> !llvm.ptr
      %s2 = func.call @seg_new(%c0, %c0, %c0) : (i64, i64, i64) -> !llvm.ptr
      %b1.z = llvm.mlir.zero : !llvm.ptr
      %b1 = llvm.icmp "eq" %s1, %b1.z : !llvm.ptr
      %b2.z = llvm.mlir.zero : !llvm.ptr
      %b2 = llvm.icmp "eq" %s2, %b2.z : !llvm.ptr
      %bad = arith.ori %b1, %b2 : i1
      %rr = scf.if %bad -> (i64) {
        llvm.call @free(%s1) : (!llvm.ptr) -> ()
        llvm.call @free(%s2) : (!llvm.ptr) -> ()
        scf.yield %enomem : i64
      } else {
        %start = layout.load %cand, @iova_seg::@start : !llvm.ptr -> i64
        %st = func.call @aligned(%start, %mask, %phase) : (i64, i64, i64) -> i64
        func.call @fl_remove(%a, %cand) : (!llvm.ptr, !llvm.ptr) -> ()
        %m = func.call @carve(%a, %cand, %st, %n, %c1, %s1, %s2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        func.call @h_insert(%a, %m) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %st : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Free with the arena lock held.
  func.func private @xfree(%a: !llvm.ptr, %start: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %s = func.call @h_take(%a, %start, %n) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %sn.z = llvm.mlir.zero : !llvm.ptr
    %sn = llvm.icmp "eq" %s, %sn.z : !llvm.ptr
    %r = scf.if %sn -> (i64) {
      scf.yield %einval : i64
    } else {
      layout.store %c0, %s, @iova_seg::@kind : i64, !llvm.ptr
      %free = layout.load %a, @iova_arena::@free_units : !llvm.ptr -> i64
      %free1 = arith.addi %free, %n : i64
      layout.store %free1, %a, @iova_arena::@free_units : i64, !llvm.ptr
      // Merge with a free predecessor.
      %pv = layout.load %s, @iova_seg::@aprev : !llvm.ptr -> !llvm.ptr
      %pn.z = llvm.mlir.zero : !llvm.ptr
      %pn = llvm.icmp "eq" %pv, %pn.z : !llvm.ptr
      %pfree = scf.if %pn -> (i1) {
        %f = arith.constant false
        scf.yield %f : i1
      } else {
        %k = layout.load %pv, @iova_seg::@kind : !llvm.ptr -> i64
        %z = arith.cmpi eq, %k, %c0 : i64
        scf.yield %z : i1
      }
      %cur = scf.if %pfree -> (!llvm.ptr) {
        func.call @fl_remove(%a, %pv) : (!llvm.ptr, !llvm.ptr) -> ()
        %ps = layout.load %pv, @iova_seg::@size : !llvm.ptr -> i64
        %ns = arith.addi %ps, %n : i64
        layout.store %ns, %pv, @iova_seg::@size : i64, !llvm.ptr
        func.call @unlink(%s) : (!llvm.ptr) -> ()
        llvm.call @free(%s) : (!llvm.ptr) -> ()
        scf.yield %pv : !llvm.ptr
      } else {
        scf.yield %s : !llvm.ptr
      }
      // Merge with a free successor.
      %nx = layout.load %cur, @iova_seg::@anext : !llvm.ptr -> !llvm.ptr
      %nn.z = llvm.mlir.zero : !llvm.ptr
      %nn = llvm.icmp "eq" %nx, %nn.z : !llvm.ptr
      %nfree = scf.if %nn -> (i1) {
        %f = arith.constant false
        scf.yield %f : i1
      } else {
        %k = layout.load %nx, @iova_seg::@kind : !llvm.ptr -> i64
        %z = arith.cmpi eq, %k, %c0 : i64
        scf.yield %z : i1
      }
      scf.if %nfree {
        func.call @fl_remove(%a, %nx) : (!llvm.ptr, !llvm.ptr) -> ()
        %cs = layout.load %cur, @iova_seg::@size : !llvm.ptr -> i64
        %xs = layout.load %nx, @iova_seg::@size : !llvm.ptr -> i64
        %ns = arith.addi %cs, %xs : i64
        layout.store %ns, %cur, @iova_seg::@size : i64, !llvm.ptr
        func.call @unlink(%nx) : (!llvm.ptr) -> ()
        llvm.call @free(%nx) : (!llvm.ptr) -> ()
      }
      func.call @fl_insert(%a, %cur) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  //===-- arena API ---------------------------------------------------------===//

  func.func @iova_create(%base: i64, %end: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c63 = arith.constant 63 : i64
    %c512 = arith.constant 512 : i64
    %c608 = layout.size @iova_arena
    %ncpu = layout.constant @MAX_CPUS
    %ncls = layout.constant @IOVA_CLASSES
    %csz = layout.size @iova_cache
    %dsz = layout.size @mag_depot
    %rcb = arith.muli %ncpu, %csz : i64
    %dpb = arith.muli %ncls, %dsz : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %valid = arith.cmpi ult, %base, %end : i64
    %r = scf.if %valid -> (!llvm.ptr) {
      %a = llvm.call @alloc_zeroed(%c608) : (i64) -> !llvm.ptr
      %h = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
      %rc = llvm.call @alloc_zeroed(%rcb) : (i64) -> !llvm.ptr
      %dp = llvm.call @alloc_zeroed(%dpb) : (i64) -> !llvm.ptr
      %size = arith.subi %end, %base : i64
      %s = func.call @seg_new(%base, %size, %c0) : (i64, i64, i64) -> !llvm.ptr
      %b0.z = llvm.mlir.zero : !llvm.ptr
      %b0 = llvm.icmp "eq" %a, %b0.z : !llvm.ptr
      %b1.z = llvm.mlir.zero : !llvm.ptr
      %b1 = llvm.icmp "eq" %h, %b1.z : !llvm.ptr
      %b2.z = llvm.mlir.zero : !llvm.ptr
      %b2 = llvm.icmp "eq" %rc, %b2.z : !llvm.ptr
      %b3.z = llvm.mlir.zero : !llvm.ptr
      %b3 = llvm.icmp "eq" %dp, %b3.z : !llvm.ptr
      %b4.z = llvm.mlir.zero : !llvm.ptr
      %b4 = llvm.icmp "eq" %s, %b4.z : !llvm.ptr
      %o0 = arith.ori %b0, %b1 : i1
      %o1 = arith.ori %o0, %b2 : i1
      %o2 = arith.ori %o1, %b3 : i1
      %bad = arith.ori %o2, %b4 : i1
      %rr = scf.if %bad -> (!llvm.ptr) {
        llvm.call @free(%a) : (!llvm.ptr) -> ()
        llvm.call @free(%h) : (!llvm.ptr) -> ()
        llvm.call @free(%rc) : (!llvm.ptr) -> ()
        llvm.call @free(%dp) : (!llvm.ptr) -> ()
        llvm.call @free(%s) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      } else {
        layout.store %base, %a, @iova_arena::@base : i64, !llvm.ptr
        layout.store %end, %a, @iova_arena::@end : i64, !llvm.ptr
        layout.store %s, %a, @iova_arena::@first : !llvm.ptr, !llvm.ptr
        layout.store %size, %a, @iova_arena::@free_units : i64, !llvm.ptr
        layout.store %h, %a, @iova_arena::@hash : !llvm.ptr, !llvm.ptr
        layout.store %c63, %a, @iova_arena::@hash_mask : i64, !llvm.ptr
        layout.store %rc, %a, @iova_arena::@caches : !llvm.ptr, !llvm.ptr
        layout.store %dp, %a, @iova_arena::@depot : !llvm.ptr, !llvm.ptr
        %rounds = layout.constant @IOVA_MAG
        %maxf = layout.constant @IOVA_DEPOT
        %c1d = arith.constant 1 : i64
        %fr = work.fn_addr @cb_refill
        %fs = work.fn_addr @cb_spill
        %fn = work.fn_addr @cb_mnew
        %ff = work.fn_addr @cb_mfree
        scf.for %k = %c0 to %ncls step %c1d : i64 {
          %d = func.call @depot(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.call @mag_depot_init(%d, %rounds, %maxf, %c1d, %a, %k, %fr, %fs, %fn, %ff) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        }
        func.call @fl_insert(%a, %s) : (!llvm.ptr, !llvm.ptr) -> ()
        %la = llvm.mlir.addressof @live_arenas : !llvm.ptr
        %c1l = arith.constant 1 : i64
        %o = llvm.atomicrmw add %la, %c1l monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        scf.yield %a : !llvm.ptr
      }
      scf.yield %rr : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @iova_destroy(%a: !llvm.ptr) {
    // Cached ranges go back to the arena (and their magazines are freed)
    // before the arena itself.
    %drained = func.call @iova_drain(%a) : (!llvm.ptr) -> i64
    %first = layout.load %a, @iova_arena::@first : !llvm.ptr -> !llvm.ptr
    %e = scf.while (%s = %first) : (!llvm.ptr) -> !llvm.ptr {
      %sn.z = llvm.mlir.zero : !llvm.ptr
      %sn = llvm.icmp "eq" %s, %sn.z : !llvm.ptr
      %t = arith.constant true
      %more = arith.xori %sn, %t : i1
      scf.condition(%more) %s : !llvm.ptr
    } do {
    ^bb0(%s2: !llvm.ptr):
      %nx = layout.load %s2, @iova_seg::@anext : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%s2) : (!llvm.ptr) -> ()
      scf.yield %nx : !llvm.ptr
    }
    %h = layout.load %a, @iova_arena::@hash : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%h) : (!llvm.ptr) -> ()
    %rc = layout.load %a, @iova_arena::@caches : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%rc) : (!llvm.ptr) -> ()
    %dp = layout.load %a, @iova_arena::@depot : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%dp) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    %la = llvm.mlir.addressof @live_arenas : !llvm.ptr
    %m1 = arith.constant -1 : i64
    %o = llvm.atomicrmw add %la, %m1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  func.func @iova_live() -> i64 {
    %la = llvm.mlir.addressof @live_arenas : !llvm.ptr
    %v = llvm.load %la atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  // Arena allocation; on -ENOSPC the caches are drained and it is retried.
  func.func @iova_alloc(%a: !llvm.ptr, %n: i64, %align: i64, %phase: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %pos = arith.cmpi ugt, %n, %c0 : i64
    %am1 = arith.subi %align, %c1 : i64
    %pw = arith.andi %align, %am1 : i64
    %pow2 = arith.cmpi eq, %pw, %c0 : i64
    %anz = arith.cmpi ne, %align, %c0 : i64
    %ph = arith.cmpi ult, %phase, %align : i64
    %v0 = arith.andi %pos, %pow2 : i1
    %v1 = arith.andi %v0, %anz : i1
    %valid = arith.andi %v1, %ph : i1
    %r = scf.if %valid -> (i64) {
      %fl = llvm.call @spin_lock_irqsave(%a) : (!llvm.ptr) -> i64
      %x = func.call @xalloc(%a, %n, %align, %phase) : (!llvm.ptr, i64, i64, i64) -> i64
      llvm.call @spin_unlock_irqrestore(%a, %fl) : (!llvm.ptr, i64) -> ()
      %full = arith.cmpi eq, %x, %enospc : i64
      %y = scf.if %full -> (i64) {
        %got = func.call @iova_drain(%a) : (!llvm.ptr) -> i64
        %some = arith.cmpi ne, %got, %c0 : i64
        %z = scf.if %some -> (i64) {
          %fl2 = llvm.call @spin_lock_irqsave(%a) : (!llvm.ptr) -> i64
          %w = func.call @xalloc(%a, %n, %align, %phase) : (!llvm.ptr, i64, i64, i64) -> i64
          llvm.call @spin_unlock_irqrestore(%a, %fl2) : (!llvm.ptr, i64) -> ()
          scf.yield %w : i64
        } else {
          scf.yield %x : i64
        }
        scf.yield %z : i64
      } else {
        scf.yield %x : i64
      }
      scf.yield %y : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @iova_free(%a: !llvm.ptr, %start: i64, %n: i64) -> i64 {
    %fl = llvm.call @spin_lock_irqsave(%a) : (!llvm.ptr) -> i64
    %r = func.call @xfree(%a, %start, %n) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @spin_unlock_irqrestore(%a, %fl) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  func.func @iova_reserve(%a: !llvm.ptr, %start: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%a) : (!llvm.ptr) -> i64
    %stop = arith.addi %start, %n : i64
    %first = layout.load %a, @iova_arena::@first : !llvm.ptr -> !llvm.ptr
    %w:2 = scf.while (%s = %first, %err = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %sn.z = llvm.mlir.zero : !llvm.ptr
      %sn = llvm.icmp "eq" %s, %sn.z : !llvm.ptr
      %clean = arith.cmpi eq, %err, %c0 : i64
      %live = arith.xori %sn, %true : i1
      %go0 = arith.andi %live, %clean : i1
      %go = scf.if %go0 -> (i1) {
        %ss = layout.load %s, @iova_seg::@start : !llvm.ptr -> i64
        %b = arith.cmpi ult, %ss, %stop : i64
        scf.yield %b : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %s, %err : !llvm.ptr, i64
    } do {
    ^bb0(%s2: !llvm.ptr, %e2: i64):
      %ss = layout.load %s2, @iova_seg::@start : !llvm.ptr -> i64
      %sz = layout.load %s2, @iova_seg::@size : !llvm.ptr -> i64
      %kind = layout.load %s2, @iova_seg::@kind : !llvm.ptr -> i64
      %se = arith.addi %ss, %sz : i64
      %lo = arith.maxui %ss, %start : i64
      %hi = arith.minui %se, %stop : i64
      %ov = arith.cmpi ult, %lo, %hi : i64
      %isfree = arith.cmpi eq, %kind, %c0 : i64
      %isalloc = arith.cmpi eq, %kind, %c1 : i64
      %take = arith.andi %ov, %isfree : i1
      %clash = arith.andi %ov, %isalloc : i1
      %res:2 = scf.if %take -> (!llvm.ptr, i64) {
        %n1 = func.call @seg_new(%c0, %c0, %c0) : (i64, i64, i64) -> !llvm.ptr
        %n2 = func.call @seg_new(%c0, %c0, %c0) : (i64, i64, i64) -> !llvm.ptr
        %b1.z = llvm.mlir.zero : !llvm.ptr
        %b1 = llvm.icmp "eq" %n1, %b1.z : !llvm.ptr
        %b2.z = llvm.mlir.zero : !llvm.ptr
        %b2 = llvm.icmp "eq" %n2, %b2.z : !llvm.ptr
        %bad = arith.ori %b1, %b2 : i1
        %o:2 = scf.if %bad -> (!llvm.ptr, i64) {
          llvm.call @free(%n1) : (!llvm.ptr) -> ()
          llvm.call @free(%n2) : (!llvm.ptr) -> ()
          scf.yield %null, %enomem : !llvm.ptr, i64
        } else {
          func.call @fl_remove(%a, %s2) : (!llvm.ptr, !llvm.ptr) -> ()
          %len = arith.subi %hi, %lo : i64
          %m = func.call @carve(%a, %s2, %lo, %len, %c2, %n1, %n2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          %nx = layout.load %m, @iova_seg::@anext : !llvm.ptr -> !llvm.ptr
          scf.yield %nx, %c0 : !llvm.ptr, i64
        }
        scf.yield %o#0, %o#1 : !llvm.ptr, i64
      } else {
        %nx = layout.load %s2, @iova_seg::@anext : !llvm.ptr -> !llvm.ptr
        %e = arith.select %clash, %ebusy, %c0 : i64
        scf.yield %nx, %e : !llvm.ptr, i64
      }
      scf.yield %res#0, %res#1 : !llvm.ptr, i64
    }
    llvm.call @spin_unlock_irqrestore(%a, %fl) : (!llvm.ptr, i64) -> ()
    return %w#1 : i64
  }

  func.func @iova_find(%a: !llvm.ptr, %u: i64) -> i64 {
    %erange = arith.constant -34 : i64
    %true = arith.constant true
    %fl = llvm.call @spin_lock_irqsave(%a) : (!llvm.ptr) -> i64
    %first = layout.load %a, @iova_arena::@first : !llvm.ptr -> !llvm.ptr
    %w = scf.while (%s = %first) : (!llvm.ptr) -> !llvm.ptr {
      %sn.z = llvm.mlir.zero : !llvm.ptr
      %sn = llvm.icmp "eq" %s, %sn.z : !llvm.ptr
      %stop = scf.if %sn -> (i1) {
        scf.yield %true : i1
      } else {
        %ss = layout.load %s, @iova_seg::@start : !llvm.ptr -> i64
        %sz = layout.load %s, @iova_seg::@size : !llvm.ptr -> i64
        %se = arith.addi %ss, %sz : i64
        %in = arith.cmpi ult, %u, %se : i64
        scf.yield %in : i1
      }
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %s : !llvm.ptr
    } do {
    ^bb0(%s2: !llvm.ptr):
      %nx = layout.load %s2, @iova_seg::@anext : !llvm.ptr -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    %wn.z = llvm.mlir.zero : !llvm.ptr
    %wn = llvm.icmp "eq" %w, %wn.z : !llvm.ptr
    %r = scf.if %wn -> (i64) {
      scf.yield %erange : i64
    } else {
      %ss = layout.load %w, @iova_seg::@start : !llvm.ptr -> i64
      %below = arith.cmpi ult, %u, %ss : i64
      %k = layout.load %w, @iova_seg::@kind : !llvm.ptr -> i64
      %x = arith.select %below, %erange, %k : i64
      scf.yield %x : i64
    }
    llvm.call @spin_unlock_irqrestore(%a, %fl) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  func.func @iova_free_units(%a: !llvm.ptr) -> i64 {
    %fl = llvm.call @spin_lock_irqsave(%a) : (!llvm.ptr) -> i64
    %v = layout.load %a, @iova_arena::@free_units : !llvm.ptr -> i64
    llvm.call @spin_unlock_irqrestore(%a, %fl) : (!llvm.ptr, i64) -> ()
    return %v : i64
  }

  func.func @iova_free_segments(%a: !llvm.ptr) -> i64 {
    %fl = llvm.call @spin_lock_irqsave(%a) : (!llvm.ptr) -> i64
    %v = layout.load %a, @iova_arena::@free_segs : !llvm.ptr -> i64
    llvm.call @spin_unlock_irqrestore(%a, %fl) : (!llvm.ptr, i64) -> ()
    return %v : i64
  }

  //===-- per-CPU caches (mm/magazine.mlir) ---------------------------------===//

  func.func private @cpu_cache(%a: !llvm.ptr, %cpu: i64) -> !llvm.ptr {
    %rc = layout.load %a, @iova_arena::@caches : !llvm.ptr -> !llvm.ptr
    %csz = layout.size @iova_cache
    %o = arith.muli %cpu, %csz : i64
    %c = llvm.getelementptr %rc[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %c : !llvm.ptr
  }
  func.func private @depot(%a: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %dp = layout.load %a, @iova_arena::@depot : !llvm.ptr -> !llvm.ptr
    %dsz = layout.size @mag_depot
    %o = arith.muli %k, %dsz : i64
    %d = llvm.getelementptr %dp[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %d : !llvm.ptr
  }

  // Backing-layer callbacks of class k's depot (ctx = arena, arg = k):
  // size-aligned 2^k-unit ranges straight from the arena, without the
  // drain-and-retry of iova_alloc (a miss is retried by the caller).
  func.func private @cb_refill(%a: !llvm.ptr, %k: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %size = arith.shli %c1, %k : i64
    %fl = llvm.call @spin_lock_irqsave(%a) : (!llvm.ptr) -> i64
    %got = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %i, %n : i64
      %ok = scf.if %more -> (i1) {
        %s = func.call @xalloc(%a, %size, %size, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        %good = arith.cmpi sge, %s, %c0 : i64
        scf.if %good {
          %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %s, %p : i64, !llvm.ptr
        }
        scf.yield %good : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%ok) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    llvm.call @spin_unlock_irqrestore(%a, %fl) : (!llvm.ptr, i64) -> ()
    return %got : i64
  }
  func.func private @cb_spill(%a: !llvm.ptr, %k: i64, %starts: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %size = arith.shli %c1, %k : i64
    %fl = llvm.call @spin_lock_irqsave(%a) : (!llvm.ptr) -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %starts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %p : !llvm.ptr -> i64
      %e = func.call @xfree(%a, %s, %size) : (!llvm.ptr, i64, i64) -> i64
    }
    llvm.call @spin_unlock_irqrestore(%a, %fl) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @cb_mnew(%a: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %r = layout.constant @IOVA_MAG
    %b = llvm.call @mag_bytes(%r) : (i64) -> i64
    %m = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    return %m : !llvm.ptr
  }
  func.func private @cb_mfree(%a: !llvm.ptr, %k: i64, %m: !llvm.ptr) {
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return
  }

  // Class of an n-unit fast request: ceil(log2 n), cached when <= 5.
  func.func private @cls(%n: i64) -> i64 {
    %k = func.call @clog2(%n) : (i64) -> i64
    return %k : i64
  }

  func.func @iova_alloc_fast(%a: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ncls = layout.constant @IOVA_CLASSES
    %einval = arith.constant -22 : i64
    %zero = arith.cmpi eq, %n, %c0 : i64
    %k = func.call @cls(%n) : (i64) -> i64
    %big = arith.cmpi uge, %k, %ncls : i64
    %r = scf.if %zero -> (i64) {
      scf.yield %einval : i64
    } else {
      %rr = scf.if %big -> (i64) {
        %x = func.call @iova_alloc(%a, %n, %c1, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %fl = native.irq_save
        %cpu = llvm.call @cpu_id() : () -> i64
        %c = func.call @cpu_cache(%a, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @spin_lock(%c) : (!llvm.ptr) -> ()
        %pair = layout.addr %c, @iova_cache::@mags[%k] : !llvm.ptr
        %d = func.call @depot(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %hit = llvm.call @mag_get(%d, %pair, %slot) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
        llvm.call @spin_unlock(%c) : (!llvm.ptr) -> ()
        native.irq_restore %fl
        %res = scf.if %hit -> (i64) {
          %v = llvm.load %slot : !llvm.ptr -> i64
          scf.yield %v : i64
        } else {
          // Miss (the arena had no aligned range): the arena path drains
          // every cache and retries.
          %size = arith.shli %c1, %k : i64
          %x = func.call @iova_alloc(%a, %size, %size, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %res : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @iova_free_fast(%a: !llvm.ptr, %start: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ncls = layout.constant @IOVA_CLASSES
    %einval = arith.constant -22 : i64
    %zero = arith.cmpi eq, %n, %c0 : i64
    %k = func.call @cls(%n) : (i64) -> i64
    %big = arith.cmpi uge, %k, %ncls : i64
    %size = arith.shli %c1, %k : i64
    %sm = arith.subi %size, %c1 : i64
    %mis = arith.andi %start, %sm : i64
    %misaligned = arith.cmpi ne, %mis, %c0 : i64
    %r = scf.if %zero -> (i64) {
      scf.yield %einval : i64
    } else {
      %rr = scf.if %big -> (i64) {
        %x = func.call @iova_free(%a, %start, %n) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        %rm = scf.if %misaligned -> (i64) {
          scf.yield %einval : i64
        } else {
          %fl = native.irq_save
          %cpu = llvm.call @cpu_id() : () -> i64
          %c = func.call @cpu_cache(%a, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.call @spin_lock(%c) : (!llvm.ptr) -> ()
          %pair = layout.addr %c, @iova_cache::@mags[%k] : !llvm.ptr
          %d = func.call @depot(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.call @mag_put(%d, %pair, %start) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          llvm.call @spin_unlock(%c) : (!llvm.ptr) -> ()
          native.irq_restore %fl
          scf.yield %c0 : i64
        }
        scf.yield %rm : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Unit i of iova_drain: CPU i's magazines (under its cache lock) for i <
  // MAX_CPUS, else the depot of class i - MAX_CPUS; ranges returned.
  func.func private @drain_unit(%a: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ncls = layout.constant @IOVA_CLASSES
    %ncpu = layout.constant @MAX_CPUS
    %iscpu = arith.cmpi ult, %i, %ncpu : i64
    %r = scf.if %iscpu -> (i64) {
      %c = func.call @cpu_cache(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%c) : (!llvm.ptr) -> i64
      %s = scf.for %k = %c0 to %ncls step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %pair = layout.addr %c, @iova_cache::@mags[%k] : !llvm.ptr
        %d = func.call @depot(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %x = llvm.call @mag_pair_drain(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
        %s1 = arith.addi %acc, %x : i64
        scf.yield %s1 : i64
      }
      llvm.call @spin_unlock_irqrestore(%c, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield %s : i64
    } else {
      %k = arith.subi %i, %ncpu : i64
      %fl = native.irq_save
      %d = func.call @depot(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.call @mag_depot_drain(%d) : (!llvm.ptr) -> i64
      native.irq_restore %fl
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Returns every cached range (all CPUs' magazines and the depots) to the
  // arena; the magazines are freed.  Returns the number of ranges.  The
  // MAX_CPUS + IOVA_CLASSES units hold their own locks and spill straight
  // to the arena (mag_pair_drain does not go through the depot), so their
  // order does not matter: a work.parallel_reduce over them when the
  // caller may block (its join waits); in atomic context (a DMA mapping
  // from an interrupt or under a spinlock) the caller drains them itself.
  func.func @iova_drain(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ncls = layout.constant @IOVA_CLASSES
    %ncpu = layout.constant @MAX_CPUS
    %n = arith.addi %ncpu, %ncls : i64
    %mb = llvm.call @sched_may_block() : () -> i1
    %t = scf.if %mb -> (i64) {
      %s = work.parallel_reduce addi %c0 to %n {
      ^bb0(%i: i64):
        %x = func.call @drain_unit(%a, %i) : (!llvm.ptr, i64) -> i64
        work.reduce_yield %x
      }
      scf.yield %s : i64
    } else {
      %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %x = func.call @drain_unit(%a, %i) : (!llvm.ptr, i64) -> i64
        %s1 = arith.addi %acc, %x : i64
        scf.yield %s1 : i64
      }
      scf.yield %s : i64
    }
    return %t : i64
  }
}
