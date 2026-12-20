// Bounded variable-size pool (spec 7.2, 26.4): Two-Level Segregated Fit,
// Masmano, Ripoll, Crespo and Real, "TLSF: a New Dynamic Memory Allocator
// for Real-Time Systems" (ECRTS 2004), with the block and mapping details
// of Conte's TLSF 3 implementation.
//
// Free blocks sit on segregated lists indexed by (fl, sl): fl is the size's
// power of two (class 0 holds blocks below 256 bytes, split linearly in
// 16-byte steps), sl one of 16 linear subdivisions of that power.  Two
// bitmaps (one bit per first-level class, one word per class for its
// second-level lists) find the first non-empty list at or above the
// request's class with two find-first-set operations.  Allocation rounds
// the request up to the next list boundary ("good fit"), so any block on
// the list found is large enough: O(1) worst case, internal fragmentation
// below 1/16 of the block.  Freeing merges with both physical neighbours
// through boundary tags (the size word and, while the previous block is
// free, a back pointer): O(1).  The bookkeeping is bounded by
// construction: one header per block, fixed bitmaps and list heads.
//
// Memory comes in areas, naturally aligned 2 MiB buddy blocks (order 9)
// from the page allocator: a 64-byte @tlsf_area header, blocks, a
// zero-sized sentinel.  Every page of an area carries the TLSF descriptor
// bit (guest/layout/mm.mlir DESC_TLSF), so free() finds the area, and
// through it the pool, of any block in O(1).  A pool grows by one area
// when no list holds a fitting block; an area that becomes one free block
// goes back to the page allocator once the pool keeps another area's worth
// of free bytes (one spare area of hysteresis).  The page allocator call
// happens outside the pool lock.
//
// One pool per use: the shared variable-size pools serve alloc_var
// (mm/heap.mlir), variable-size buffers of up to VAR_MAX bytes that would
// lose up to half their memory to power-of-two page rounding (the store's
// chunk cache: 64 KiB chunks plus a header).  Pool operations take the
// pool's spinlock with interrupts disabled, so they are usable in any
// context; the lock and an area allocation are the costs the O(1) bound
// excludes (spec 26.4).
//
// The shared pool is one pool per NUMA node (var_pool(node); alloc_var
// takes its CPU's node), as jemalloc's arenas and mimalloc's per-thread
// heaps shard theirs (Leijen, Zorn and de Moura, "Mimalloc: Free List
// Sharding in Action", APLAS 2019): CPUs of different nodes never share a
// pool lock, and a node's areas come from its own memory.  A pool with an
// owner node takes frees from other nodes as mimalloc's thread-delayed
// free does: the block is pushed with one CAS on the pool's MPSC
// @deferred list (the link in its payload), and the owner frees the whole
// list under its lock on its next allocation, free, statistics read or
// heap_drain_all (var_drain_all): O(1) for the remote CPU, O(deferred)
// for the owner, no remote lock taken and no remote free-list lines
// written.  Lifetime-group pools (mm/group.mlir) have no owner and free
// directly.  test_tlsf_remote frees blocks across CPUs and nodes and
// prints the cycles of local and deferred frees.
//
//   tlsf_alloc(pool, n) -> p | null    16-byte aligned, n <= 2 MiB - 96
//   tlsf_free(p)                       p from any pool (deferred to an
//                                      owned pool of another node)
//   tlsf_stat(pool, k) -> value | -EINVAL: 0 areas, 1 area bytes,
//       2 bytes in use (payload), 3 free bytes, 4 metadata bytes (block
//       headers, area headers and sentinels, the control block),
//       5 blocks in use, 6 free blocks
//   var_pool(node) -> node's shared pool
//   var_stat(k) -> tlsf_stat(pool, k) summed over the node pools
//   var_drain_all()                    every node pool's deferred frees
module {
  // One shared variable-size pool per NUMA node (MAX_NODES x @tlsf_pool).
  llvm.mlir.global internal @var_pools(dense<0> : tensor<2176xi64>) {alignment = 64 : i64} : !llvm.array<2176 x i64>
  llvm.mlir.global internal constant @msg_badfree("tlsf: free of a block that is not in use\00")

  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @phys_alloc(i64, i64) -> !llvm.ptr
  llvm.func @phys_free_order(!llvm.ptr, i64)
  llvm.func @phys_desc_set(i64, i64)

  // The shared variable-size pool of `node` (alloc_var takes the
  // current CPU's); marks it owned by that node, so frees from other
  // nodes are deferred to it (header).  The mark is written once: a store
  // on every call would take the line from the CPUs of other nodes that
  // read it on each remote free.
  func.func @var_pool(%node: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @var_pools : !llvm.ptr
    %sz = layout.size @tlsf_pool
    %o = arith.muli %node, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %own = arith.addi %node, %c1 : i64
    %cur = layout.load %p, @tlsf_pool::@owner atomic monotonic : !llvm.ptr -> i64
    %unset = arith.cmpi ne, %cur, %own : i64
    scf.if %unset {
      layout.store %own, %p, @tlsf_pool::@owner atomic monotonic : i64, !llvm.ptr
    }
    return %p : !llvm.ptr
  }

  // tlsf_stat key k summed over every node's shared pool.
  func.func @var_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @MAX_NODES
    %t = scf.for %node = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p = func.call @var_pool(%node) : (i64) -> !llvm.ptr
      %v = func.call @tlsf_stat(%p, %k) : (!llvm.ptr, i64) -> i64
      %a = arith.addi %acc, %v : i64
      scf.yield %a : i64
    }
    return %t : i64
  }

  // Frees every node pool's deferred blocks (heap_drain_all).
  func.func @var_drain_all() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @MAX_NODES
    scf.for %node = %c0 to %n step %c1 : i64 {
      %p = func.call @var_pool(%node) : (i64) -> !llvm.ptr
      %lk = layout.addr %p, @tlsf_pool::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %z = llvm.mlir.zero : !llvm.ptr
      %rel = func.call @drain_locked(%p, %z) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      func.call @release_areas(%rel) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- size words -------------------------------------------------===//

  func.func private @bsize(%b: !llvm.ptr) -> i64 {
    %m = arith.constant -4 : i64
    %s = layout.load %b, @tlsf_block::@size : !llvm.ptr -> i64
    %r = arith.andi %s, %m : i64
    return %r : i64
  }
  func.func private @bflags(%b: !llvm.ptr) -> i64 {
    %m = arith.constant 3 : i64
    %s = layout.load %b, @tlsf_block::@size : !llvm.ptr -> i64
    %r = arith.andi %s, %m : i64
    return %r : i64
  }
  func.func private @set_size(%b: !llvm.ptr, %size: i64, %flags: i64) {
    %v = arith.ori %size, %flags : i64
    layout.store %v, %b, @tlsf_block::@size : i64, !llvm.ptr
    return
  }
  // Sets (on) or clears the flag bits `f` of b.
  func.func private @set_flag(%b: !llvm.ptr, %f: i64, %on: i1) {
    %s = layout.load %b, @tlsf_block::@size : !llvm.ptr -> i64
    %set = arith.ori %s, %f : i64
    %neg = arith.constant -1 : i64
    %nf = arith.xori %f, %neg : i64
    %clr = arith.andi %s, %nf : i64
    %v = arith.select %on, %set, %clr : i64
    layout.store %v, %b, @tlsf_block::@size : i64, !llvm.ptr
    return
  }
  func.func private @next_phys(%b: !llvm.ptr) -> !llvm.ptr {
    %s = func.call @bsize(%b) : (!llvm.ptr) -> i64
    %n = llvm.getelementptr %b[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %n : !llvm.ptr
  }

  //===-- mapping ----------------------------------------------------===//

  // (fl, sl) of a block size (>= 32).
  func.func private @mapping(%size: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c63 = arith.constant 63 : i64
    %c256 = arith.constant 256 : i64
    %slc = layout.constant @TLSF_SL_COUNT
    %small = arith.cmpi ult, %size, %c256 : i64
    %lz = math.ctlz %size : i64
    %msb = arith.subi %c63, %lz : i64
    %sh = arith.subi %msb, %c4 : i64
    %shs = arith.select %small, %c4, %sh : i64
    %q = arith.shrui %size, %shs : i64
    %slbig = arith.xori %q, %slc : i64
    %sl = arith.select %small, %q, %slbig : i64
    %flbig = arith.subi %msb, %c7 : i64
    %fl = arith.select %small, %c0, %flbig : i64
    return %fl, %sl : i64, i64
  }

  // (fl, sl) of the first list whose every block holds `size` bytes.
  func.func private @mapping_search(%size: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c63 = arith.constant 63 : i64
    %c256 = arith.constant 256 : i64
    %big = arith.cmpi uge, %size, %c256 : i64
    %lz = math.ctlz %size : i64
    %msb = arith.subi %c63, %lz : i64
    %sh = arith.subi %msb, %c4 : i64
    %step = arith.shli %c1, %sh : i64
    %r0 = arith.subi %step, %c1 : i64
    %up = arith.addi %size, %r0 : i64
    %s = arith.select %big, %up, %size : i64
    %fl, %sl = func.call @mapping(%s) : (i64) -> (i64, i64)
    return %fl, %sl : i64, i64
  }

  func.func private @head_of(%pool: !llvm.ptr, %fl: i64, %sl: i64) -> !llvm.ptr {
    %slc = layout.constant @TLSF_SL_COUNT
    %r = arith.muli %fl, %slc : i64
    %i = arith.addi %r, %sl : i64
    %h = layout.addr %pool, @tlsf_pool::@heads[%i] : !llvm.ptr
    return %h : !llvm.ptr
  }

  //===-- free lists --------------------------------------------------===//

  func.func private @insert_free(%pool: !llvm.ptr, %b: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %size = func.call @bsize(%b) : (!llvm.ptr) -> i64
    %fl, %sl = func.call @mapping(%size) : (i64) -> (i64, i64)
    %h = func.call @head_of(%pool, %fl, %sl) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %first = llvm.load %h : !llvm.ptr -> !llvm.ptr
    layout.store %first, %b, @tlsf_block::@next_free : !llvm.ptr, !llvm.ptr
    layout.store %z, %b, @tlsf_block::@prev_free : !llvm.ptr, !llvm.ptr
    %has = llvm.icmp "ne" %first, %z : !llvm.ptr
    scf.if %has {
      layout.store %b, %first, @tlsf_block::@prev_free : !llvm.ptr, !llvm.ptr
    }
    llvm.store %b, %h : !llvm.ptr, !llvm.ptr
    %fm = layout.load %pool, @tlsf_pool::@fl_map : !llvm.ptr -> i64
    %fb = arith.shli %c1, %fl : i64
    %fm1 = arith.ori %fm, %fb : i64
    layout.store %fm1, %pool, @tlsf_pool::@fl_map : i64, !llvm.ptr
    %sm = layout.load %pool, @tlsf_pool::@sl_map[%fl] : !llvm.ptr -> i64
    %sb = arith.shli %c1, %sl : i64
    %sm1 = arith.ori %sm, %sb : i64
    layout.store %sm1, %pool, @tlsf_pool::@sl_map[%fl] : i64, !llvm.ptr
    %nb = layout.load %pool, @tlsf_pool::@free_blocks : !llvm.ptr -> i64
    %nb1 = arith.addi %nb, %c1 : i64
    layout.store %nb1, %pool, @tlsf_pool::@free_blocks : i64, !llvm.ptr
    %fbytes = layout.load %pool, @tlsf_pool::@free_bytes : !llvm.ptr -> i64
    %fbytes1 = arith.addi %fbytes, %size : i64
    layout.store %fbytes1, %pool, @tlsf_pool::@free_bytes : i64, !llvm.ptr
    return
  }

  func.func private @remove_free(%pool: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %size = func.call @bsize(%b) : (!llvm.ptr) -> i64
    %fl, %sl = func.call @mapping(%size) : (i64) -> (i64, i64)
    %h = func.call @head_of(%pool, %fl, %sl) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %next = layout.load %b, @tlsf_block::@next_free : !llvm.ptr -> !llvm.ptr
    %prev = layout.load %b, @tlsf_block::@prev_free : !llvm.ptr -> !llvm.ptr
    %hasn = llvm.icmp "ne" %next, %z : !llvm.ptr
    scf.if %hasn {
      layout.store %prev, %next, @tlsf_block::@prev_free : !llvm.ptr, !llvm.ptr
    }
    %hasp = llvm.icmp "ne" %prev, %z : !llvm.ptr
    scf.if %hasp {
      layout.store %next, %prev, @tlsf_block::@next_free : !llvm.ptr, !llvm.ptr
    } else {
      llvm.store %next, %h : !llvm.ptr, !llvm.ptr
      scf.if %hasn {
      } else {
        %sm = layout.load %pool, @tlsf_pool::@sl_map[%fl] : !llvm.ptr -> i64
        %sb = arith.shli %c1, %sl : i64
        %nsb = arith.xori %sb, %neg : i64
        %sm1 = arith.andi %sm, %nsb : i64
        layout.store %sm1, %pool, @tlsf_pool::@sl_map[%fl] : i64, !llvm.ptr
        %empty = arith.cmpi eq, %sm1, %c0 : i64
        scf.if %empty {
          %fm = layout.load %pool, @tlsf_pool::@fl_map : !llvm.ptr -> i64
          %fb = arith.shli %c1, %fl : i64
          %nfb = arith.xori %fb, %neg : i64
          %fm1 = arith.andi %fm, %nfb : i64
          layout.store %fm1, %pool, @tlsf_pool::@fl_map : i64, !llvm.ptr
        }
      }
    }
    %nb = layout.load %pool, @tlsf_pool::@free_blocks : !llvm.ptr -> i64
    %nb1 = arith.subi %nb, %c1 : i64
    layout.store %nb1, %pool, @tlsf_pool::@free_blocks : i64, !llvm.ptr
    %fbytes = layout.load %pool, @tlsf_pool::@free_bytes : !llvm.ptr -> i64
    %fbytes1 = arith.subi %fbytes, %size : i64
    layout.store %fbytes1, %pool, @tlsf_pool::@free_bytes : i64, !llvm.ptr
    return
  }

  // The first free block on a list at or above (fl, sl), or null: two
  // find-first-set operations over the bitmaps.
  func.func private @find_suitable(%pool: !llvm.ptr, %fl: i64, %sl: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %flc = layout.constant @TLSF_FL_COUNT
    %inr = arith.cmpi ult, %fl, %flc : i64
    %r = scf.if %inr -> (!llvm.ptr) {
      %sm = layout.load %pool, @tlsf_pool::@sl_map[%fl] : !llvm.ptr -> i64
      %mask = arith.shli %neg, %sl : i64
      %here = arith.andi %sm, %mask : i64
      %some = arith.cmpi ne, %here, %c0 : i64
      %res:3 = scf.if %some -> (i1, i64, i64) {
        %t = arith.constant true
        scf.yield %t, %fl, %here : i1, i64, i64
      } else {
        %fm = layout.load %pool, @tlsf_pool::@fl_map : !llvm.ptr -> i64
        %fl1 = arith.addi %fl, %c1 : i64
        %fmask = arith.shli %neg, %fl1 : i64
        %above = arith.andi %fm, %fmask : i64
        %any = arith.cmpi ne, %above, %c0 : i64
        %f2 = math.cttz %above : i64
        %f3 = arith.select %any, %f2, %c0 : i64
        %sm2 = layout.load %pool, @tlsf_pool::@sl_map[%f3] : !llvm.ptr -> i64
        scf.yield %any, %f3, %sm2 : i1, i64, i64
      }
      %b = scf.if %res#0 -> (!llvm.ptr) {
        %s2 = math.cttz %res#2 : i64
        %h = func.call @head_of(%pool, %res#1, %s2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %v = llvm.load %h : !llvm.ptr -> !llvm.ptr
        scf.yield %v : !llvm.ptr
      } else {
        scf.yield %z : !llvm.ptr
      }
      scf.yield %b : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  //===-- areas -------------------------------------------------------===//

  // Bytes of the single free block a fresh area holds.
  func.func private @area_span() -> i64 {
    %ab = layout.constant @TLSF_AREA_BYTES
    %ah = layout.size @tlsf_area
    %hdr = layout.constant @TLSF_HDR
    %a = arith.subi %ab, %ah : i64
    %s = arith.subi %a, %hdr : i64
    return %s : i64
  }

  // Turns the fresh 2 MiB block `a` into an area of `pool` (lock held):
  // one free block, then the sentinel.
  func.func private @area_add(%pool: !llvm.ptr, %a: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %first = layout.load %pool, @tlsf_pool::@areas : !llvm.ptr -> !llvm.ptr
    layout.store %first, %a, @tlsf_area::@next : !llvm.ptr, !llvm.ptr
    layout.store %z, %a, @tlsf_area::@prev : !llvm.ptr, !llvm.ptr
    layout.store %pool, %a, @tlsf_area::@pool : !llvm.ptr, !llvm.ptr
    %has = llvm.icmp "ne" %first, %z : !llvm.ptr
    scf.if %has {
      layout.store %a, %first, @tlsf_area::@prev : !llvm.ptr, !llvm.ptr
    }
    layout.store %a, %pool, @tlsf_pool::@areas : !llvm.ptr, !llvm.ptr
    %n = layout.load %pool, @tlsf_pool::@nareas : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %pool, @tlsf_pool::@nareas : i64, !llvm.ptr
    %ah = layout.size @tlsf_area
    %b = llvm.getelementptr %a[%ah] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %span = func.call @area_span() : () -> i64
    %free = layout.constant @TLSF_FREE
    func.call @set_size(%b, %span, %free) : (!llvm.ptr, i64, i64) -> ()
    layout.store %z, %b, @tlsf_block::@prev_phys : !llvm.ptr, !llvm.ptr
    %sent = llvm.getelementptr %b[%span] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pf = layout.constant @TLSF_PREV_FREE
    func.call @set_size(%sent, %c0, %pf) : (!llvm.ptr, i64, i64) -> ()
    layout.store %b, %sent, @tlsf_block::@prev_phys : !llvm.ptr, !llvm.ptr
    func.call @insert_free(%pool, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // Unlinks area a from its pool (lock held).
  func.func private @area_unlink(%pool: !llvm.ptr, %a: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %next = layout.load %a, @tlsf_area::@next : !llvm.ptr -> !llvm.ptr
    %prev = layout.load %a, @tlsf_area::@prev : !llvm.ptr -> !llvm.ptr
    %hasn = llvm.icmp "ne" %next, %z : !llvm.ptr
    scf.if %hasn {
      layout.store %prev, %next, @tlsf_area::@prev : !llvm.ptr, !llvm.ptr
    }
    %hasp = llvm.icmp "ne" %prev, %z : !llvm.ptr
    scf.if %hasp {
      layout.store %next, %prev, @tlsf_area::@next : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %next, %pool, @tlsf_pool::@areas : !llvm.ptr, !llvm.ptr
    }
    %n = layout.load %pool, @tlsf_pool::@nareas : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %pool, @tlsf_pool::@nareas : i64, !llvm.ptr
    return
  }

  // Marks every page of the area at pa with descriptor value d.
  func.func private @area_desc(%pa: i64, %d: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %order = layout.constant @TLSF_AREA_ORDER
    %pages = arith.shli %c1, %order : i64
    %pfn0 = arith.shrui %pa, %c12 : i64
    scf.for %k = %c0 to %pages step %c1 : i64 {
      %pfn = arith.addi %pfn0, %k : i64
      llvm.call @phys_desc_set(%pfn, %d) : (i64, i64) -> ()
    }
    return
  }

  //===-- allocation --------------------------------------------------===//

  // Takes a block of `need` bytes (lock held); null when none fits.
  func.func private @take(%pool: !llvm.ptr, %need: i64) -> !llvm.ptr {
    %c32 = arith.constant 32 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %free = layout.constant @TLSF_FREE
    %pf = layout.constant @TLSF_PREV_FREE
    %true = arith.constant true
    %false = arith.constant false
    %fl, %sl = func.call @mapping_search(%need) : (i64) -> (i64, i64)
    %b = func.call @find_suitable(%pool, %fl, %sl) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %b, %z : !llvm.ptr
    scf.if %got {
      func.call @remove_free(%pool, %b) : (!llvm.ptr, !llvm.ptr) -> ()
      %size = func.call @bsize(%b) : (!llvm.ptr) -> i64
      %flags = func.call @bflags(%b) : (!llvm.ptr) -> i64
      %pfl = arith.andi %flags, %pf : i64
      %rest = arith.subi %size, %need : i64
      %split = arith.cmpi uge, %rest, %c32 : i64
      scf.if %split {
        %r = llvm.getelementptr %b[%need] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @set_size(%r, %rest, %free) : (!llvm.ptr, i64, i64) -> ()
        %nx = func.call @next_phys(%r) : (!llvm.ptr) -> !llvm.ptr
        layout.store %r, %nx, @tlsf_block::@prev_phys : !llvm.ptr, !llvm.ptr
        func.call @insert_free(%pool, %r) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @set_size(%b, %need, %pfl) : (!llvm.ptr, i64, i64) -> ()
      } else {
        func.call @set_size(%b, %size, %pfl) : (!llvm.ptr, i64, i64) -> ()
        %nx = func.call @next_phys(%b) : (!llvm.ptr) -> !llvm.ptr
        func.call @set_flag(%nx, %pf, %false) : (!llvm.ptr, i64, i1) -> ()
      }
      %c1 = arith.constant 1 : i64
      %ub = layout.load %pool, @tlsf_pool::@used_blocks : !llvm.ptr -> i64
      %ub1 = arith.addi %ub, %c1 : i64
      layout.store %ub1, %pool, @tlsf_pool::@used_blocks : i64, !llvm.ptr
      %bs = func.call @bsize(%b) : (!llvm.ptr) -> i64
      %hdr = layout.constant @TLSF_HDR
      %pay = arith.subi %bs, %hdr : i64
      %uy = layout.load %pool, @tlsf_pool::@used_bytes : !llvm.ptr -> i64
      %uy1 = arith.addi %uy, %pay : i64
      layout.store %uy1, %pool, @tlsf_pool::@used_bytes : i64, !llvm.ptr
    }
    return %b : !llvm.ptr
  }

  func.func @tlsf_alloc(%pool: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %m16 = arith.constant -16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hdr = layout.constant @TLSF_HDR
    %span = func.call @area_span() : () -> i64
    %r0 = arith.addi %n, %c15 : i64
    %r1 = arith.andi %r0, %m16 : i64
    %r2 = arith.addi %r1, %hdr : i64
    %need = arith.maxui %r2, %c32 : i64
    %fits = arith.cmpi ule, %need, %span : i64
    %r = scf.if %fits -> (!llvm.ptr) {
      %lk = layout.addr %pool, @tlsf_pool::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %zr = llvm.mlir.zero : !llvm.ptr
      %rel = func.call @drain_locked(%pool, %zr) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %b0 = func.call @take(%pool, %need) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      func.call @release_areas(%rel) : (!llvm.ptr) -> ()
      %none = llvm.icmp "eq" %b0, %z : !llvm.ptr
      %b = scf.if %none -> (!llvm.ptr) {
        // Grow by one area, allocated without the pool lock.
        %order = layout.constant @TLSF_AREA_ORDER
        %np = work.percpu_ref @percpu::@node
        %node = llvm.load %np : !llvm.ptr -> i64
        %a = llvm.call @phys_alloc(%order, %node) : (i64, i64) -> !llvm.ptr
        %oom = llvm.icmp "eq" %a, %z : !llvm.ptr
        %b1 = scf.if %oom -> (!llvm.ptr) {
          scf.yield %z : !llvm.ptr
        } else {
          %pa = llvm.ptrtoint %a : !llvm.ptr to i64
          %d = layout.constant @DESC_TLSF
          func.call @area_desc(%pa, %d) : (i64, i64) -> ()
          %fl2 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
          func.call @area_add(%pool, %a) : (!llvm.ptr, !llvm.ptr) -> ()
          %b2 = func.call @take(%pool, %need) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.call @spin_unlock_irqrestore(%lk, %fl2) : (!llvm.ptr, i64) -> ()
          scf.yield %b2 : !llvm.ptr
        }
        scf.yield %b1 : !llvm.ptr
      } else {
        scf.yield %b0 : !llvm.ptr
      }
      %got = llvm.icmp "ne" %b, %z : !llvm.ptr
      %p = llvm.getelementptr %b[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %res = arith.select %got, %p, %z : !llvm.ptr
      scf.yield %res : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // The area holding address p (areas are 2 MiB aligned).
  func.func private @area_of(%p: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %ab = layout.constant @TLSF_AREA_BYTES
    %m0 = arith.subi %ab, %c1 : i64
    %m = arith.xori %m0, %neg : i64
    %pi = llvm.ptrtoint %p : !llvm.ptr to i64
    %ai = arith.andi %pi, %m : i64
    %a = llvm.inttoptr %ai : i64 to !llvm.ptr
    return %a : !llvm.ptr
  }

  // Frees block p of `pool` (lock held); returns its area, unlinked, when
  // it became wholly free and goes back to the page allocator (the caller
  // does that after unlocking: release_areas), else null.
  func.func private @free_locked(%pool: !llvm.ptr, %p: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %free = layout.constant @TLSF_FREE
    %pf = layout.constant @TLSF_PREV_FREE
    %hdr = layout.constant @TLSF_HDR
    %nhdr = arith.subi %c0, %hdr : i64
    %a = func.call @area_of(%p) : (!llvm.ptr) -> !llvm.ptr
    %b0 = llvm.getelementptr %p[%nhdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %f0 = func.call @bflags(%b0) : (!llvm.ptr) -> i64
    %isfree = arith.andi %f0, %free : i64
    %bad = arith.cmpi ne, %isfree, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @msg_badfree : !llvm.ptr
      %pi = llvm.ptrtoint %p : !llvm.ptr to i64
      llvm.call @r0_panic(%m, %pi) : (!llvm.ptr, i64) -> ()
    }
    %s0 = func.call @bsize(%b0) : (!llvm.ptr) -> i64
    %pay = arith.subi %s0, %hdr : i64
    %ub = layout.load %pool, @tlsf_pool::@used_blocks : !llvm.ptr -> i64
    %ub1 = arith.subi %ub, %c1 : i64
    layout.store %ub1, %pool, @tlsf_pool::@used_blocks : i64, !llvm.ptr
    %uy = layout.load %pool, @tlsf_pool::@used_bytes : !llvm.ptr -> i64
    %uy1 = arith.subi %uy, %pay : i64
    layout.store %uy1, %pool, @tlsf_pool::@used_bytes : i64, !llvm.ptr
    // Merge with the previous physical block while it is free.
    %pfb = arith.andi %f0, %pf : i64
    %prevfree = arith.cmpi ne, %pfb, %c0 : i64
    %b1 = scf.if %prevfree -> (!llvm.ptr) {
      %pv = layout.load %b0, @tlsf_block::@prev_phys : !llvm.ptr -> !llvm.ptr
      func.call @remove_free(%pool, %pv) : (!llvm.ptr, !llvm.ptr) -> ()
      %ps = func.call @bsize(%pv) : (!llvm.ptr) -> i64
      %pfl = func.call @bflags(%pv) : (!llvm.ptr) -> i64
      %ns = arith.addi %ps, %s0 : i64
      func.call @set_size(%pv, %ns, %pfl) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %pv : !llvm.ptr
    } else {
      %f1 = arith.ori %f0, %free : i64
      func.call @set_size(%b0, %s0, %f1) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %b0 : !llvm.ptr
    }
    // Merge with the next physical block when it is free.
    %nx = func.call @next_phys(%b1) : (!llvm.ptr) -> !llvm.ptr
    %nf = func.call @bflags(%nx) : (!llvm.ptr) -> i64
    %nfb = arith.andi %nf, %free : i64
    %nextfree = arith.cmpi ne, %nfb, %c0 : i64
    scf.if %nextfree {
      func.call @remove_free(%pool, %nx) : (!llvm.ptr, !llvm.ptr) -> ()
      %ms = func.call @bsize(%b1) : (!llvm.ptr) -> i64
      %xs = func.call @bsize(%nx) : (!llvm.ptr) -> i64
      %mf = func.call @bflags(%b1) : (!llvm.ptr) -> i64
      %t = arith.addi %ms, %xs : i64
      func.call @set_size(%b1, %t, %mf) : (!llvm.ptr, i64, i64) -> ()
    }
    %after = func.call @next_phys(%b1) : (!llvm.ptr) -> !llvm.ptr
    func.call @set_flag(%after, %pf, %true) : (!llvm.ptr, i64, i1) -> ()
    layout.store %b1, %after, @tlsf_block::@prev_phys : !llvm.ptr, !llvm.ptr
    // A wholly free area goes back while another area's worth stays free.
    %span = func.call @area_span() : () -> i64
    %whole_s = func.call @bsize(%b1) : (!llvm.ptr) -> i64
    %whole = arith.cmpi eq, %whole_s, %span : i64
    %fb = layout.load %pool, @tlsf_pool::@free_bytes : !llvm.ptr -> i64
    %spare = arith.cmpi uge, %fb, %span : i64
    %release = arith.andi %whole, %spare : i1
    scf.if %release {
      func.call @area_unlink(%pool, %a) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      func.call @insert_free(%pool, %b1) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %r = arith.select %release, %a, %z : !llvm.ptr
    return %r : !llvm.ptr
  }

  // Frees every block on pool's deferred list (lock held), adding the
  // areas to release to the list `rel` (linked through @tlsf_area::@next);
  // returns the list.  O(deferred blocks).
  func.func private @drain_locked(%pool: !llvm.ptr, %rel: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %dp = layout.addr %pool, @tlsf_pool::@deferred : !llvm.ptr
    %h0 = llvm.load %dp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %some = llvm.icmp "ne" %h0, %z : !llvm.ptr
    %r = scf.if %some -> (!llvm.ptr) {
      %h = llvm.atomicrmw xchg %dp, %z acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %out:2 = scf.while (%b = %h, %acc = %rel) : (!llvm.ptr, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
        %more = llvm.icmp "ne" %b, %z : !llvm.ptr
        scf.condition(%more) %b, %acc : !llvm.ptr, !llvm.ptr
      } do {
      ^bb0(%b: !llvm.ptr, %acc: !llvm.ptr):
        %next = llvm.load %b : !llvm.ptr -> !llvm.ptr
        %a = func.call @free_locked(%pool, %b) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %gone = llvm.icmp "ne" %a, %z : !llvm.ptr
        %acc1 = scf.if %gone -> (!llvm.ptr) {
          layout.store %acc, %a, @tlsf_area::@next : !llvm.ptr, !llvm.ptr
          scf.yield %a : !llvm.ptr
        } else {
          scf.yield %acc : !llvm.ptr
        }
        scf.yield %next, %acc1 : !llvm.ptr, !llvm.ptr
      }
      scf.yield %out#1 : !llvm.ptr
    } else {
      scf.yield %rel : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Returns the areas of list `rel` (drain_locked) to the page allocator.
  func.func private @release_areas(%rel: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %order = layout.constant @TLSF_AREA_ORDER
    %e = scf.while (%a = %rel) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %a, %z : !llvm.ptr
      scf.condition(%more) %a : !llvm.ptr
    } do {
    ^bb0(%a: !llvm.ptr):
      %next = layout.load %a, @tlsf_area::@next : !llvm.ptr -> !llvm.ptr
      %pa = llvm.ptrtoint %a : !llvm.ptr to i64
      func.call @area_desc(%pa, %c0) : (i64, i64) -> ()
      llvm.call @phys_free_order(%a, %order) : (!llvm.ptr, i64) -> ()
      scf.yield %next : !llvm.ptr
    }
    return
  }

  // Frees block p of any pool.  A block of another node's pool (one with
  // an owner) is pushed on that pool's deferred list with one CAS and
  // freed by the owner's next allocation (mimalloc's thread-delayed free:
  // no remote lock, no remote list lines touched); otherwise it is freed
  // under the pool lock, along with whatever was deferred to it.
  func.func @tlsf_free(%p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %a = func.call @area_of(%p) : (!llvm.ptr) -> !llvm.ptr
    %pool = layout.load %a, @tlsf_area::@pool : !llvm.ptr -> !llvm.ptr
    %owner = layout.load %pool, @tlsf_pool::@owner atomic monotonic : !llvm.ptr -> i64
    %np = work.percpu_ref @percpu::@node
    %node = llvm.load %np : !llvm.ptr -> i64
    %mine1 = arith.addi %node, %c1 : i64
    %owned = arith.cmpi ne, %owner, %c0 : i64
    %other = arith.cmpi ne, %owner, %mine1 : i64
    %remote = arith.andi %owned, %other : i1
    scf.if %remote {
      %dp = layout.addr %pool, @tlsf_pool::@deferred : !llvm.ptr
      %h0 = llvm.load %dp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %fin = scf.while (%h = %h0) : (!llvm.ptr) -> !llvm.ptr {
        llvm.store %h, %p : !llvm.ptr, !llvm.ptr
        %pair = llvm.cmpxchg %dp, %h, %p release monotonic : !llvm.ptr, !llvm.ptr
        %ok = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
        %cur = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
        %t = arith.constant true
        %again = arith.xori %ok, %t : i1
        scf.condition(%again) %cur : !llvm.ptr
      } do {
      ^bb0(%h: !llvm.ptr):
        scf.yield %h : !llvm.ptr
      }
    } else {
      %lk = layout.addr %pool, @tlsf_pool::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %a1 = func.call @free_locked(%pool, %p) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %gone = llvm.icmp "ne" %a1, %z : !llvm.ptr
      scf.if %gone {
        layout.store %z, %a1, @tlsf_area::@next : !llvm.ptr, !llvm.ptr
      }
      %rel = func.call @drain_locked(%pool, %a1) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      func.call @release_areas(%rel) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @tlsf_stat(%pool: !llvm.ptr, %k: i64) -> i64 {
    %c6 = arith.constant 6 : i64
    %einval = arith.constant -22 : i64
    %okk = arith.cmpi ule, %k, %c6 : i64
    %r = scf.if %okk -> (i64) {
      %lk = layout.addr %pool, @tlsf_pool::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %zr = llvm.mlir.zero : !llvm.ptr
      %rel = func.call @drain_locked(%pool, %zr) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %na = layout.load %pool, @tlsf_pool::@nareas : !llvm.ptr -> i64
      %ub = layout.load %pool, @tlsf_pool::@used_blocks : !llvm.ptr -> i64
      %uy = layout.load %pool, @tlsf_pool::@used_bytes : !llvm.ptr -> i64
      %fbk = layout.load %pool, @tlsf_pool::@free_blocks : !llvm.ptr -> i64
      %fby = layout.load %pool, @tlsf_pool::@free_bytes : !llvm.ptr -> i64
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      func.call @release_areas(%rel) : (!llvm.ptr) -> ()
      %ab = layout.constant @TLSF_AREA_BYTES
      %ki = arith.index_cast %k : i64 to index
      %v = scf.index_switch %ki -> i64
      case 0 {
        scf.yield %na : i64
      }
      case 1 {
        %b = arith.muli %na, %ab : i64
        scf.yield %b : i64
      }
      case 2 {
        scf.yield %uy : i64
      }
      case 3 {
        scf.yield %fby : i64
      }
      case 4 {
        // Area bytes not handed out as payload or free space, plus the
        // control block.
        %b = arith.muli %na, %ab : i64
        %m0 = arith.subi %b, %uy : i64
        %m1 = arith.subi %m0, %fby : i64
        %ctl = layout.size @tlsf_pool
        %m = arith.addi %m1, %ctl : i64
        scf.yield %m : i64
      }
      case 5 {
        scf.yield %ub : i64
      }
      default {
        scf.yield %fbk : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
