// Small-object allocator (spec 7.2): slab caches with per-CPU magazines
// and a depot, after Bonwick, "The Slab Allocator: An Object-Caching
// Kernel Memory Allocator" (USENIX Summer 1994) and Bonwick & Adams,
// "Magazines and Vmem" (USENIX 2001).  The common allocation and free
// touch only the calling CPU's two magazines; the depot and slab layer are
// per cache and NUMA node (@slab_node: Linux SLUB's kmem_cache_node
// partial lists, with the per-node depot that Linux 6.18's sheaves call
// the barn), each with its own lock, so CPUs of different nodes never
// meet on a depot or slab lock.  A CPU allocates from its node's depot
// and slabs (new slabs come from its node's memory and record that home
// node in their header); a free of an object homed on another node goes
// straight to that node's slab layer (SLUB's remote free) instead of the
// freeing CPU's magazines, so magazines and depots only ever cache local
// memory.  test_slab_nodes checks the per-node invariants under
// cross-node frees and prints the cycles of local and remote frees.
//
// Caches 0..SLAB_CLASSES-1 are the 24 generic size classes from 16 B to
// 2 KiB (multiples of 16, then 32/64/128/256 steps) behind alloc().  The
// caches after them are typed (spec 7.2 "typed slab pools"): one per hot
// object type (guest/layout/mm.mlir: SLAB_TASK, SLAB_TCP_CONN), whose
// object stride is the type's size rounded to a 64-byte line (so objects
// never share a line with a neighbour) and whose slab order is the
// smallest of 0..3 leaving at most 1/8 of the slab unused (a 400-byte
// task takes 448 bytes, 9 to a page with 64 bytes to spare, where the
// generic 448-byte class shares its slabs with every other object of that
// size; the 1024-byte hot part of a TCP connection takes 1024 bytes, 7 to
// an 8 KiB slab).
// Objects of one type share slabs, so their lifetimes do not pin slabs of
// unrelated objects, and each type is accounted on its own.  A slab
// is a naturally aligned buddy block (generic classes: order 0 up to
// 512 B, order 1 up to 1 KiB, order 2 above) with a @slab_hdr; every page
// of a slab carries SLAB|cache in its page descriptor, so free() returns
// any object to its cache without the caller naming it.  The per-CPU
// layer is the shared magazine/depot cache (mm/magazine.mlir) with this
// slab layer as its backing store: SLAB_MAG_ROUNDS objects per magazine,
// an unbounded depot.  A magazine is itself an
// object of the 256-byte class SLAB_MAG_CLASS, so reclaim returns all
// memory; when no magazine can be allocated, single objects go straight to
// and from the slab layer.  slab_init (boot, after phys_init) sets up every
// cache.
//
// Free-list hardening (Linux CONFIG_SLAB_FREELIST_HARDENED): the link in a
// free object is stored XORed with a per-cache random key and the
// byte-swapped address it is stored at, and is checked when it is followed
// (it must decode to null or into the object area of the same slab), so a
// stray write into a free object (an overflow from the object before it, a
// write after free) panics naming that object when the slab layer next
// reaches it, rather than handing out a wild pointer; freeing the object
// at the head of its slab's free list panics as a double free.  Cost: a
// byte swap and two XORs per link, plus a few compares per object taken
// from a slab; the magazine fast path is unchanged.
//
// Accounting (spec 33.8): each cache and node counts its slabs and the
// objects handed out of its slab layer under its lock (slab_cache_stat
// sums the nodes); slab_cache_stat splits
// those into objects in use and objects parked in magazines (read without
// the CPUs' cooperation, so momentarily approximate), free slots, slab
// bytes and metadata bytes.
//
//   slab_alloc(cache) -> p | null       slab_free(p, cache)
//   slab_zalloc(cache) -> p | null       zeroed object of a typed cache
//   slab_cache_stat(cache, k) -> value | -EINVAL: 0 object stride,
//       1 objects in use, 2 objects cached in magazines, 3 free slots in
//       slabs, 4 slabs, 5 slab bytes, 6 metadata bytes (slab headers,
//       magazines and their per-CPU slots)
//   slab_cache_name(cache) -> NUL-terminated name
//   sc_for_size(n) -> generic class    sc_size(cache) -> object stride
// Costs: O(1) amortised per allocation and free; slab_cache_stat O(CPUs),
// a work.parallel_reduce over the per-CPU magazines.
module {
  llvm.mlir.global internal constant @sc_sizes(dense<[16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048]> : tensor<24xi64>) {alignment = 64 : i64} : !llvm.array<24 x i64>
  // sc_for_size: class of the sizes ((i - 1) * 16, i * 16], i = 0..128
  // (the smallest @sc_sizes entry >= i * 16).
  llvm.mlir.global internal constant @sc_lut(dense<[0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23]> : tensor<129xi8>) {alignment = 64 : i64} : !llvm.array<129 x i8>
  // @slab_class per cache (SLAB_CACHES x 64 bytes).
  llvm.mlir.global internal @classes(dense<0> : tensor<208xi64>) {alignment = 64 : i64} : !llvm.array<208 x i64>
  // @slab_node per cache and node (SLAB_CACHES x MAX_NODES x 192 bytes).
  llvm.mlir.global internal @snodes(dense<0> : tensor<4992xi64>) {alignment = 64 : i64} : !llvm.array<4992 x i64>
  // @mag_pair per CPU per cache (MAX_CPUS x SLAB_CACHES x 16 bytes).
  llvm.mlir.global internal @cpu_mags(dense<0> : tensor<3328xi64>) {alignment = 64 : i64} : !llvm.array<3328 x i64>
  llvm.mlir.global internal constant @name_generic("size class\00")
  llvm.mlir.global internal constant @name_task("task\00")
  llvm.mlir.global internal constant @name_tcp("tcp_conn\00")
  llvm.mlir.global internal constant @msg_bad_link("slab: corrupted free-list link (overflow or use after free) in object\00")
  llvm.mlir.global internal constant @msg_double_free("slab: double free of object\00")
  llvm.mlir.global external @cpu_count() : i64

  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @phys_alloc(i64, i64) -> !llvm.ptr
  llvm.func @phys_free_order(!llvm.ptr, i64)
  llvm.func @phys_desc_set(i64, i64)
  llvm.func @il_push(!llvm.ptr, !llvm.ptr)
  llvm.func @il_remove(!llvm.ptr)
  llvm.func @il_first(!llvm.ptr) -> !llvm.ptr
  llvm.func @mag_depot_init(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @mag_get(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
  llvm.func @mag_put_rounds(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @mag_pair_drain(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mag_depot_drain(!llvm.ptr) -> i64
  llvm.func @mag_bytes(i64) -> i64
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @mix64(i64) -> i64
  llvm.func @cpu_features() -> i64

  // Object stride of cache c.
  func.func @sc_size(%c: i64) -> i64 {
    %cls = func.call @class_of(%c) : (i64) -> !llvm.ptr
    %v = layout.load %cls, @slab_class::@size : !llvm.ptr -> i64
    return %v : i64
  }

  // Smallest class whose size is >= n (n <= 2048), in O(1): every class
  // size is a multiple of 16, so the class depends only on ceil(n / 16)
  // = (n + 15) >> 4, an index into @sc_lut.
  func.func @sc_for_size(%n: i64) -> i64 {
    %c15 = arith.constant 15 : i64
    %c4 = arith.constant 4 : i64
    %r0 = arith.addi %n, %c15 : i64
    %i = arith.shrui %r0, %c4 : i64
    %t = llvm.mlir.addressof @sc_lut : !llvm.ptr
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %p : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @sc_order(%c: i64) -> i64 {
    %cls = func.call @class_of(%c) : (i64) -> !llvm.ptr
    %v = layout.load %cls, @slab_class::@order : !llvm.ptr -> i64
    return %v : i64
  }

  // Slab order of a generic class of `size` bytes.
  func.func private @generic_order(%s: i64) -> i64 {
    %c512 = arith.constant 512 : i64
    %c1024 = arith.constant 1024 : i64
    %o0 = arith.constant 0 : i64
    %o1 = arith.constant 1 : i64
    %o2 = arith.constant 2 : i64
    %le512 = arith.cmpi ule, %s, %c512 : i64
    %le1k = arith.cmpi ule, %s, %c1024 : i64
    %a = arith.select %le1k, %o1, %o2 : i64
    %r = arith.select %le512, %o0, %a : i64
    return %r : i64
  }

  // Slab order of a typed cache with object stride s: the smallest order
  // 0..3 whose slab wastes at most 1/8 of its bytes (else 3).
  func.func private @typed_order(%s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %hdr = layout.size @slab_hdr
    %r = scf.while (%o = %c0) : (i64) -> i64 {
      %pages = arith.shli %c1, %o : i64
      %bytes = arith.shli %pages, %c12 : i64
      %room = arith.subi %bytes, %hdr : i64
      %n = arith.divui %room, %s : i64
      %used = arith.muli %n, %s : i64
      %waste = arith.subi %bytes, %used : i64
      %eighth = arith.shrui %bytes, %c3 : i64
      %bad = arith.cmpi ugt, %waste, %eighth : i64
      %more = arith.cmpi ult, %o, %c3 : i64
      %go = arith.andi %bad, %more : i1
      scf.condition(%go) %o : i64
    } do {
    ^bb0(%o: i64):
      %o1 = arith.addi %o, %c1 : i64
      scf.yield %o1 : i64
    }
    return %r : i64
  }

  func.func private @class_of(%c: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @classes : !llvm.ptr
    %sz = layout.size @slab_class
    %o = arith.muli %c, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Per-node state of cache c on `node`.
  func.func private @snode(%c: i64, %node: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @snodes : !llvm.ptr
    %nn = layout.constant @MAX_NODES
    %sz = layout.size @slab_node
    %row = arith.muli %c, %nn : i64
    %i = arith.addi %row, %node : i64
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // NUMA node of the calling CPU (interrupts off or migration harmless).
  func.func private @my_node() -> i64 {
    %np = work.percpu_ref @percpu::@node
    %n = llvm.load %np : !llvm.ptr -> i64
    return %n : i64
  }

  // Magazine pair of cache c on `cpu`.
  func.func private @mag_of(%cpu: i64, %c: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @cpu_mags : !llvm.ptr
    %nc = layout.constant @SLAB_CACHES
    %sz = layout.size @mag_pair
    %row = arith.muli %cpu, %nc : i64
    %i = arith.addi %row, %c : i64
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // This CPU's magazine pair for cache c.
  func.func private @cpu_mag(%c: i64) -> !llvm.ptr {
    %cpu = llvm.call @cpu_id() : () -> i64
    %p = func.call @mag_of(%cpu, %c) : (i64, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  //===-- slab layer ----------------------------------------------------===//

  // Partial-list node of slab s, and the slab of node n.
  func.func private @link_of(%s: !llvm.ptr) -> !llvm.ptr {
    %p = layout.addr %s, @slab_hdr::@link : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @slab_of(%n: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %o = layout.offset @slab_hdr::@link
    %no = arith.subi %c0, %o : i64
    %s = llvm.getelementptr %n[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %s : !llvm.ptr
  }

  // ~(slab bytes - 1) for class c: the slab of an object is its address
  // ANDed with it (slabs are naturally aligned buddy blocks).
  func.func private @slab_mask(%c: i64) -> i64 {
    %order = func.call @sc_order(%c) : (i64) -> i64
    %page = arith.constant 4096 : i64
    %one = arith.constant 1 : i64
    %neg1 = arith.constant -1 : i64
    %bytes = arith.shli %page, %order : i64
    %m0 = arith.subi %bytes, %one : i64
    %m = arith.xori %m0, %neg1 : i64
    return %m : i64
  }

  // Free-list links (Linux SLAB_FREELIST_HARDENED, mm/slub.c
  // freelist_ptr_encode): a free object at address `at` holds its
  // successor as next ^ key ^ bswap(at), key the cache's random @key.  A
  // stray write into a free object (an overflow from its neighbour, a
  // write after free) or a forged link then decodes to an address outside
  // the object's slab, which link_load rejects with a panic naming the
  // object instead of handing out the address; the byte swap makes the
  // high (constant) bits of `at` cover the low bits of next.  O(1).
  func.func private @link_store(%key: i64, %next: !llvm.ptr, %at: !llvm.ptr) {
    %ni = llvm.ptrtoint %next : !llvm.ptr to i64
    %ai = llvm.ptrtoint %at : !llvm.ptr to i64
    %sw = llvm.intr.bswap(%ai) : (i64) -> i64
    %k = arith.xori %key, %sw : i64
    %v = arith.xori %ni, %k : i64
    llvm.store %v, %at : i64, !llvm.ptr
    return
  }

  func.func private @link_load(%key: i64, %start: i64, %limit: i64, %last: i1, %at: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %v = llvm.load %at : !llvm.ptr -> i64
    %ai = llvm.ptrtoint %at : !llvm.ptr to i64
    %sw = llvm.intr.bswap(%ai) : (i64) -> i64
    %k = arith.xori %key, %sw : i64
    %ni = arith.xori %v, %k : i64
    %end = arith.cmpi eq, %ni, %c0 : i64
    %off = arith.subi %ni, %start : i64
    %inside = arith.cmpi ule, %off, %limit : i64
    %mask = arith.constant 15 : i64
    %low = arith.andi %off, %mask : i64
    %aligned = arith.cmpi eq, %low, %c0 : i64
    %body = arith.andi %inside, %aligned : i1
    %ok = arith.select %last, %end, %body : i1
    %t = arith.constant true
    %bad = arith.xori %ok, %t : i1
    scf.if %bad {
      %m = llvm.mlir.addressof @msg_bad_link : !llvm.ptr
      llvm.call @r0_panic(%m, %ai) : (!llvm.ptr, i64) -> ()
    }
    %n = llvm.inttoptr %ni : i64 to !llvm.ptr
    return %n : !llvm.ptr
  }

  // A new slab for class c homed on `node` (its pages from there when it
  // has any); null if out of memory.
  // Called without the slab lock (the page allocator's node lock is never
  // taken under it); the caller counts the slab in @slabs when it
  // publishes it on the node's partial list.
  func.func private @slab_new(%c: i64, %node: i64) -> !llvm.ptr {
    %order = func.call @sc_order(%c) : (i64) -> i64
    %s = llvm.call @phys_alloc(%order, %node) : (i64, i64) -> !llvm.ptr
    %si = llvm.ptrtoint %s : !llvm.ptr to i64
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi ne, %si, %c0 : i64
    scf.if %ok {
      %one = arith.constant 1 : i64
      %pages = arith.shli %one, %order : i64
      %c12 = arith.constant 12 : i64
      %pfn0 = arith.shrui %si, %c12 : i64
      %csh = layout.constant @DESC_CLASS_SHIFT
      %cls = arith.shli %c, %csh : i64
      %slab = arith.constant 128 : i64
      %hsh = layout.constant @DESC_SLAB_HOME_SHIFT
      %home = arith.shli %node, %hsh : i64
      %bits = arith.ori %cls, %home : i64
      %d0 = arith.ori %bits, %slab : i64
      %d = arith.ori %d0, %order : i64
      scf.for %k = %c0 to %pages step %one : i64 {
        %pfn = arith.addi %pfn0, %k : i64
        llvm.call @phys_desc_set(%pfn, %d) : (i64, i64) -> ()
      }
      %z = llvm.mlir.zero : !llvm.ptr
      layout.store %z, %s, @slab_hdr::@free : !llvm.ptr, !llvm.ptr
      layout.store %c0, %s, @slab_hdr::@issued : i64, !llvm.ptr
      layout.store %c0, %s, @slab_hdr::@inuse : i64, !llvm.ptr
      layout.store %node, %s, @slab_hdr::@node : i64, !llvm.ptr
    }
    return %s : !llvm.ptr
  }

  // Returns an unpublished slab of class c (all objects free) to the page
  // allocator.  Without the class slab lock.
  func.func private @slab_release(%c: i64, %s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %order = func.call @sc_order(%c) : (i64) -> i64
    %pages = arith.shli %c1, %order : i64
    %si = llvm.ptrtoint %s : !llvm.ptr to i64
    %pfn0 = arith.shrui %si, %c12 : i64
    scf.for %p = %c0 to %pages step %c1 : i64 {
      %pfn = arith.addi %pfn0, %p : i64
      llvm.call @phys_desc_set(%pfn, %c0) : (i64, i64) -> ()
    }
    llvm.call @phys_free_order(%s, %order) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @slab_take(%s: !llvm.ptr, %out: !llvm.ptr, %want: i64, %size: i64, %per: i64, %key: i64) -> (i64, i1) {
    %c1 = arith.constant 1 : i64
    %hdr = layout.size @slab_hdr
    %base = llvm.getelementptr %s[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = layout.load %s, @slab_hdr::@inuse : !llvm.ptr -> i64
    %issued = layout.load %s, @slab_hdr::@issued : !llvm.ptr -> i64
    %avail = arith.subi %per, %u : i64
    %take = arith.minui %want, %avail : i64
    %stop = arith.addi %u, %take : i64
    %recycled = arith.cmpi ult, %u, %issued : i64
    scf.if %recycled {
      %first = layout.load %s, @slab_hdr::@free : !llvm.ptr -> !llvm.ptr
      %until = arith.minui %issued, %stop : i64
      %start = llvm.ptrtoint %base : !llvm.ptr to i64
      %last = arith.subi %issued, %c1 : i64
      %limit = arith.muli %last, %size : i64
      %tail = scf.for %i = %u to %until step %c1 iter_args(%obj = %first) -> (!llvm.ptr) : i64 {
        %end = arith.cmpi eq, %i, %last : i64
        %next = func.call @link_load(%key, %start, %limit, %end, %obj) : (i64, i64, i64, i1, !llvm.ptr) -> !llvm.ptr
        %j = arith.subi %i, %u : i64
        %slot = llvm.getelementptr %out[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %obj, %slot : !llvm.ptr, !llvm.ptr
        scf.yield %next : !llvm.ptr
      }
      layout.store %tail, %s, @slab_hdr::@free : !llvm.ptr, !llvm.ptr
    }
    %fresh = arith.cmpi ugt, %stop, %issued : i64
    scf.if %fresh {
      scf.for %i = %issued to %stop step %c1 : i64 {
        %off = arith.muli %i, %size : i64
        %obj = llvm.getelementptr %base[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %j = arith.subi %i, %u : i64
        %slot = llvm.getelementptr %out[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %obj, %slot : !llvm.ptr, !llvm.ptr
      }
      layout.store %stop, %s, @slab_hdr::@issued : i64, !llvm.ptr
    }
    layout.store %stop, %s, @slab_hdr::@inuse : i64, !llvm.ptr
    %full = arith.cmpi eq, %stop, %per : i64
    return %take, %full : i64, i1
  }

  func.func private @central_alloc(%c: i64, %node: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cls = func.call @class_of(%c) : (i64) -> !llvm.ptr
    %size = layout.load %cls, @slab_class::@size : !llvm.ptr -> i64
    %per = layout.load %cls, @slab_class::@per_slab : !llvm.ptr -> i64
    %key = layout.load %cls, @slab_class::@key : !llvm.ptr -> i64
    %sn = func.call @snode(%c, %node) : (i64, i64) -> !llvm.ptr
    %lk = layout.addr %sn, @slab_node::@slab_lock : !llvm.ptr
    %head = layout.addr %sn, @slab_node::@partial : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    cf.br ^check(%c0 : i64)
  ^check(%k: i64):
    %more = arith.cmpi ult, %k, %n : i64
    cf.cond_br %more, ^find, ^done
  ^find:
    %link = llvm.call @il_first(%head) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %link, %z : !llvm.ptr
    cf.cond_br %none, ^grow, ^partial(%link : !llvm.ptr)
  ^grow:
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %ns = func.call @slab_new(%c, %node) : (i64, i64) -> !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %other = llvm.call @il_first(%head) : (!llvm.ptr) -> !llvm.ptr
    %raced = llvm.icmp "ne" %other, %z : !llvm.ptr
    %got = llvm.icmp "ne" %ns, %z : !llvm.ptr
    cf.cond_br %got, ^candidate, ^failed
  ^failed:
    cf.cond_br %raced, ^partial(%other : !llvm.ptr), ^done
  ^candidate:
    cf.cond_br %raced, ^surplus, ^publish
  ^surplus:
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    func.call @slab_release(%c, %ns) : (i64, !llvm.ptr) -> ()
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    cf.br ^find
  ^publish:
    %nl = func.call @link_of(%ns) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @il_push(%head, %nl) : (!llvm.ptr, !llvm.ptr) -> ()
    %ns0 = layout.load %sn, @slab_node::@slabs : !llvm.ptr -> i64
    %ns1 = arith.addi %ns0, %c1 : i64
    layout.store %ns1, %sn, @slab_node::@slabs : i64, !llvm.ptr
    cf.br ^partial(%nl : !llvm.ptr)
  ^partial(%sl: !llvm.ptr):
    %s = func.call @slab_of(%sl) : (!llvm.ptr) -> !llvm.ptr
    %dst = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %left = arith.subi %n, %k : i64
    %count, %full = func.call @slab_take(%s, %dst, %left, %size, %per, %key) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    %iu0 = layout.load %sn, @slab_node::@inuse : !llvm.ptr -> i64
    %iu1 = arith.addi %iu0, %count : i64
    layout.store %iu1, %sn, @slab_node::@inuse : i64, !llvm.ptr
    scf.if %full {
      llvm.call @il_remove(%sl) : (!llvm.ptr) -> ()
    }
    %k1 = arith.addi %k, %count : i64
    cf.br ^check(%k1 : i64)
  ^done:
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %k : i64
  }

  // Returns n objects of class c, all of slabs homed on `node`, to their
  // slabs; empty slabs go back to the page allocator after the class lock
  // is dropped (as SLUB's discard_slab), chained through their free-list
  // head meanwhile: no CPU waits on the slab lock behind a page-allocator
  // node lock.
  func.func private @central_free(%c: i64, %node: i64, %objs: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nz = llvm.mlir.zero : !llvm.ptr
    %cls = func.call @class_of(%c) : (i64) -> !llvm.ptr
    %sn = func.call @snode(%c, %node) : (i64, i64) -> !llvm.ptr
    %lk = layout.addr %sn, @slab_node::@slab_lock : !llvm.ptr
    %head = layout.addr %sn, @slab_node::@partial : !llvm.ptr
    %amask = func.call @slab_mask(%c) : (i64) -> i64
    %key = layout.load %cls, @slab_class::@key : !llvm.ptr -> i64
    %per = layout.load %cls, @slab_class::@per_slab : !llvm.ptr -> i64
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %dead = scf.for %k = %c0 to %n step %c1 iter_args(%chain = %nz) -> (!llvm.ptr) : i64 {
      %slot = llvm.getelementptr %objs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %obj = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %oi = llvm.ptrtoint %obj : !llvm.ptr to i64
      %si = arith.andi %oi, %amask : i64
      %s = llvm.inttoptr %si : i64 to !llvm.ptr
      %fp = layout.addr %s, @slab_hdr::@free : !llvm.ptr
      %first = llvm.load %fp : !llvm.ptr -> !llvm.ptr
      // Naive double-free detection (Linux set_freepointer under
      // SLAB_FREELIST_HARDENED): the object is already the list head.
      %again = llvm.icmp "eq" %first, %obj : !llvm.ptr
      scf.if %again {
        %m = llvm.mlir.addressof @msg_double_free : !llvm.ptr
        llvm.call @r0_panic(%m, %oi) : (!llvm.ptr, i64) -> ()
      }
      func.call @link_store(%key, %first, %obj) : (i64, !llvm.ptr, !llvm.ptr) -> ()
      llvm.store %obj, %fp : !llvm.ptr, !llvm.ptr
      %up = layout.addr %s, @slab_hdr::@inuse : !llvm.ptr
      %u = llvm.load %up : !llvm.ptr -> i64
      %wasfull = arith.cmpi eq, %u, %per : i64
      scf.if %wasfull {
        %sl = func.call @link_of(%s) : (!llvm.ptr) -> !llvm.ptr
        llvm.call @il_push(%head, %sl) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %u1 = arith.subi %u, %c1 : i64
      llvm.store %u1, %up : i64, !llvm.ptr
      %empty = arith.cmpi eq, %u1, %c0 : i64
      %nc = scf.if %empty -> (!llvm.ptr) {
        %sl = func.call @link_of(%s) : (!llvm.ptr) -> !llvm.ptr
        llvm.call @il_remove(%sl) : (!llvm.ptr) -> ()
        %ns0 = layout.load %sn, @slab_node::@slabs : !llvm.ptr -> i64
        %ns1 = arith.subi %ns0, %c1 : i64
        layout.store %ns1, %sn, @slab_node::@slabs : i64, !llvm.ptr
        llvm.store %chain, %fp : !llvm.ptr, !llvm.ptr
        scf.yield %s : !llvm.ptr
      } else {
        scf.yield %chain : !llvm.ptr
      }
      scf.yield %nc : !llvm.ptr
    }
    %iu0 = layout.load %sn, @slab_node::@inuse : !llvm.ptr -> i64
    %iu1 = arith.subi %iu0, %n : i64
    layout.store %iu1, %sn, @slab_node::@inuse : i64, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %end = scf.while (%s = %dead) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %s, %nz : !llvm.ptr
      scf.condition(%more) %s : !llvm.ptr
    } do {
    ^bb0(%s: !llvm.ptr):
      %fp = layout.addr %s, @slab_hdr::@free : !llvm.ptr
      %next = llvm.load %fp : !llvm.ptr -> !llvm.ptr
      func.call @slab_release(%c, %s) : (i64, !llvm.ptr) -> ()
      scf.yield %next : !llvm.ptr
    }
    return
  }

//===-- magazine layer (mm/magazine.mlir) ----------------------------===//

  // Backing-layer callbacks of node `ctx`'s depot (the node as a pointer
  // value); arg is the size class.
  func.func private @cb_refill(%ctx: !llvm.ptr, %c: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %node = llvm.ptrtoint %ctx : !llvm.ptr to i64
    %got = func.call @central_alloc(%c, %node, %out, %n) : (i64, i64, !llvm.ptr, i64) -> i64
    return %got : i64
  }
  func.func private @cb_spill(%ctx: !llvm.ptr, %c: i64, %objs: !llvm.ptr, %n: i64) {
    %node = llvm.ptrtoint %ctx : !llvm.ptr to i64
    func.call @central_free(%c, %node, %objs, %n) : (i64, i64, !llvm.ptr, i64) -> ()
    return
  }
  // Magazines are objects of SLAB_MAG_CLASS taken straight from the
  // node's slab layer, so reclaim returns them too.
  func.func private @cb_mnew(%ctx: !llvm.ptr, %c: i64) -> !llvm.ptr {
    %node = llvm.ptrtoint %ctx : !llvm.ptr to i64
    %mc = layout.constant @SLAB_MAG_CLASS
    %one = arith.constant 1 : i64
    %slot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.store %z, %slot : !llvm.ptr, !llvm.ptr
    %got = func.call @central_alloc(%mc, %node, %slot, %one) : (i64, i64, !llvm.ptr, i64) -> i64
    %m = llvm.load %slot : !llvm.ptr -> !llvm.ptr
    return %m : !llvm.ptr
  }
  func.func private @cb_mfree(%ctx: !llvm.ptr, %c: i64, %m: !llvm.ptr) {
    %mc = layout.constant @SLAB_MAG_CLASS
    %one = arith.constant 1 : i64
    %slot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %m, %slot : !llvm.ptr, !llvm.ptr
    %home = func.call @home_node(%mc, %m) : (i64, !llvm.ptr) -> i64
    func.call @central_free(%mc, %home, %slot, %one) : (i64, i64, !llvm.ptr, i64) -> ()
    return
  }

  // Home node of object `obj` of cache c (its slab header's).
  func.func private @home_node(%c: i64, %obj: !llvm.ptr) -> i64 {
    %amask = func.call @slab_mask(%c) : (i64) -> i64
    %oi = llvm.ptrtoint %obj : !llvm.ptr to i64
    %si = arith.andi %oi, %amask : i64
    %s = llvm.inttoptr %si : i64 to !llvm.ptr
    %n = layout.load %s, @slab_hdr::@node : !llvm.ptr -> i64
    return %n : i64
  }

  func.func private @depot_of(%c: i64, %node: i64) -> !llvm.ptr {
    %sn = func.call @snode(%c, %node) : (i64, i64) -> !llvm.ptr
    %d = layout.addr %sn, @slab_node::@depot : !llvm.ptr
    return %d : !llvm.ptr
  }

  // Geometry of cache c: object stride, slab order, objects per slab and
  // name.
  func.func private @cache_setup(%c: i64, %size: i64, %order: i64, %name: !llvm.ptr) {
    %hdr = layout.size @slab_hdr
    %cls = func.call @class_of(%c) : (i64) -> !llvm.ptr
    %page = arith.constant 4096 : i64
    %bytes = arith.shli %page, %order : i64
    %room = arith.subi %bytes, %hdr : i64
    %n = arith.divui %room, %size : i64
    layout.store %size, %cls, @slab_class::@size : i64, !llvm.ptr
    layout.store %order, %cls, @slab_class::@order : i64, !llvm.ptr
    layout.store %n, %cls, @slab_class::@per_slab : i64, !llvm.ptr
    layout.store %name, %cls, @slab_class::@name : !llvm.ptr, !llvm.ptr
    return
  }

  // Typed cache c for objects of `bytes`: stride rounded to 64 bytes.
  func.func private @typed_setup(%c: i64, %bytes: i64, %name: !llvm.ptr) {
    %c63 = arith.constant 63 : i64
    %m = arith.constant -64 : i64
    %r0 = arith.addi %bytes, %c63 : i64
    %size = arith.andi %r0, %m : i64
    %order = func.call @typed_order(%size) : (i64) -> i64
    func.call @cache_setup(%c, %size, %order, %name) : (i64, i64, i64, !llvm.ptr) -> ()
    return
  }

  // Seed of the free-list keys at boot, before the random generator
  // (crypto/rng.mlir) is up: an RDSEED word when the CPU has RDSEED (a few
  // retries: it may transiently fail), XORed with the TSC.
  func.func private @key_seed() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %tsc = native.rdtsc
    %rdb = layout.constant @CPUF_RDSEED
    %feat = llvm.call @cpu_features() : () -> i64
    %has = arith.andi %feat, %rdb : i64
    %hasrd = arith.cmpi ne, %has, %c0 : i64
    %rd = scf.if %hasrd -> (i64) {
      %limit = arith.constant 64 : i64
      %res:2 = scf.while (%n = %c0) : (i64) -> (i64, i64) {
        %v, %ok = native.rdseed
        %more = arith.cmpi ult, %n, %limit : i64
        %t = arith.constant true
        %nok = arith.xori %ok, %t : i1
        %retry = arith.andi %more, %nok : i1
        %vz = arith.select %ok, %v, %c0 : i64
        scf.condition(%retry) %n, %vz : i64, i64
      } do {
      ^bb0(%n2: i64, %v2: i64):
        native.pause
        %n3 = arith.addi %n2, %c1 : i64
        scf.yield %n3 : i64
      }
      scf.yield %res#1 : i64
    } else {
      scf.yield %c0 : i64
    }
    %s = arith.xori %tsc, %rd : i64
    return %s : i64
  }

  // Sets up every cache (boot, after phys_init).
  func.func @slab_init() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ng = layout.constant @SLAB_CLASSES
    %nc = layout.constant @SLAB_CACHES
    %rounds = layout.constant @SLAB_MAG_ROUNDS
    %minimum = layout.constant @SLAB_REFILL
    %z = llvm.mlir.zero : !llvm.ptr
    %gn = llvm.mlir.addressof @name_generic : !llvm.ptr
    %t = llvm.mlir.addressof @sc_sizes : !llvm.ptr
    scf.for %c = %c0 to %ng step %c1 : i64 {
      %p = llvm.getelementptr %t[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %p : !llvm.ptr -> i64
      %o = func.call @generic_order(%s) : (i64) -> i64
      func.call @cache_setup(%c, %s, %o, %gn) : (i64, i64, i64, !llvm.ptr) -> ()
    }
    %ct = layout.constant @SLAB_TASK
    %tsz = layout.size @task
    %tn = llvm.mlir.addressof @name_task : !llvm.ptr
    func.call @typed_setup(%ct, %tsz, %tn) : (i64, i64, !llvm.ptr) -> ()
    %cc = layout.constant @SLAB_TCP_CONN
    %csz = layout.size @tcp_conn
    %cn = llvm.mlir.addressof @name_tcp : !llvm.ptr
    func.call @typed_setup(%cc, %csz, %cn) : (i64, i64, !llvm.ptr) -> ()
    %fr = work.fn_addr @cb_refill
    %fs = work.fn_addr @cb_spill
    %fn = work.fn_addr @cb_mnew
    %ff = work.fn_addr @cb_mfree
    %seed = func.call @key_seed() : () -> i64
    %golden = arith.constant -7046029254386353131 : i64
    %nn = layout.constant @MAX_NODES
    scf.for %c = %c0 to %nc step %c1 : i64 {
      %cls = func.call @class_of(%c) : (i64) -> !llvm.ptr
      %per = layout.load %cls, @slab_class::@per_slab : !llvm.ptr -> i64
      %refill = arith.maxui %minimum, %per : i64
      scf.for %node = %c0 to %nn step %c1 : i64 {
        %d = func.call @depot_of(%c, %node) : (i64, i64) -> !llvm.ptr
        %ctx = llvm.inttoptr %node : i64 to !llvm.ptr
        llvm.call @mag_depot_init(%d, %rounds, %c0, %refill, %ctx, %c, %fr, %fs, %fn, %ff) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      }
      // Distinct keys per cache: splitmix64 outputs of the boot seed.
      %g = arith.muli %c, %golden : i64
      %x = arith.addi %seed, %g : i64
      %key = llvm.call @mix64(%x) : (i64) -> i64
      layout.store %key, %cls, @slab_class::@key : i64, !llvm.ptr
    }
    return
  }

  func.func @slab_alloc(%c: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %fl = native.irq_save
    %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %node = func.call @my_node() : () -> i64
    %d = func.call @depot_of(%c, %node) : (i64, i64) -> !llvm.ptr
    %pair = func.call @cpu_mag(%c) : (i64) -> !llvm.ptr
    %ok = llvm.call @mag_get(%d, %pair, %slot) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %z = llvm.mlir.zero : !llvm.ptr
    %r = scf.if %ok -> (!llvm.ptr) {
      %o = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      scf.yield %o : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    native.irq_restore %fl
    return %r : !llvm.ptr
  }

  // Frees obj of cache c: into this CPU's magazines when its slab is
  // homed on this CPU's node, else straight to its home node's slab layer
  // (SLUB's remote free), so magazines and depots only ever hold local
  // memory.
  func.func @slab_free(%obj: !llvm.ptr, %c: i64) {
    %home = func.call @home_node(%c, %obj) : (i64, !llvm.ptr) -> i64
    func.call @slab_put(%obj, %c, %home) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @slab_free_desc(%obj: !llvm.ptr, %d: i64) {
    %csh = layout.constant @DESC_CLASS_SHIFT
    %cls = arith.shrui %d, %csh : i64
    %mask = arith.constant 255 : i64
    %c = arith.andi %cls, %mask : i64
    %hsh = layout.constant @DESC_SLAB_HOME_SHIFT
    %home = arith.shrui %d, %hsh : i64
    func.call @slab_put(%obj, %c, %home) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @slab_put(%obj: !llvm.ptr, %c: i64, %home: i64) {
    %c1 = arith.constant 1 : i64
    %fl = native.irq_save
    %node = func.call @my_node() : () -> i64
    %local = arith.cmpi eq, %home, %node : i64
    scf.if %local {
      %d = func.call @depot_of(%c, %node) : (i64, i64) -> !llvm.ptr
      %pair = func.call @cpu_mag(%c) : (i64) -> !llvm.ptr
      %v = llvm.ptrtoint %obj : !llvm.ptr to i64
      %rounds = layout.constant @SLAB_MAG_ROUNDS
      llvm.call @mag_put_rounds(%d, %pair, %v, %rounds) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    } else {
      %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      llvm.store %obj, %slot : !llvm.ptr, !llvm.ptr
      func.call @central_free(%c, %home, %slot, %c1) : (i64, i64, !llvm.ptr, i64) -> ()
    }
    native.irq_restore %fl
    return
  }

  // A zeroed object of cache c (typed caches; the stride covers the type).
  func.func @slab_zalloc(%c: i64) -> !llvm.ptr {
    %p = func.call @slab_alloc(%c) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      %s = func.call @sc_size(%c) : (i64) -> i64
      %b0 = arith.constant 0 : i8
      %r = llvm.call @memset(%p, %b0, %s) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    }
    return %p : !llvm.ptr
  }

  // Returns this CPU's magazines and every depot to the slab layer,
  // releasing empty slabs to the page allocator.  Other CPUs' loaded
  // magazines stay with them.  Magazine memory goes back through
  // central_free, never into a magazine, so the cache order is free.
  func.func @slab_reclaim() {
    %fl = native.irq_save
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nc = layout.constant @SLAB_CACHES
    %node = func.call @my_node() : () -> i64
    %nn = layout.constant @MAX_NODES
    scf.for %c = %c0 to %nc step %c1 : i64 {
      %d = func.call @depot_of(%c, %node) : (i64, i64) -> !llvm.ptr
      %pair = func.call @cpu_mag(%c) : (i64) -> !llvm.ptr
      %a = llvm.call @mag_pair_drain(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.for %n = %c0 to %nn step %c1 : i64 {
        %dn = func.call @depot_of(%c, %n) : (i64, i64) -> !llvm.ptr
        %b = llvm.call @mag_depot_drain(%dn) : (!llvm.ptr) -> i64
      }
    }
    native.irq_restore %fl
    return
  }

  // Rounds held by magazine m (null: none).
  func.func private @mag_rounds(%m: !llvm.ptr) -> i64 {
    %z = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %has = llvm.icmp "ne" %m, %z : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %n = layout.load %m, @magazine::@count : !llvm.ptr -> i64
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Objects of cache c parked in magazines: the depot's full magazines
  // plus every CPU's loaded and previous ones.  Other CPUs' magazines are
  // read without their cooperation (slab memory stays mapped), so the sum
  // is a snapshot that may be off by the operations in flight.
  func.func private @cached_rounds(%c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nn = layout.constant @MAX_NODES
    %indepot = scf.for %node = %c0 to %nn step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %d = func.call @depot_of(%c, %node) : (i64, i64) -> !llvm.ptr
      %lk = layout.addr %d, @mag_depot::@lock : !llvm.ptr
      %fl = native.irq_save
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      %nf = layout.load %d, @mag_depot::@nfull : !llvm.ptr -> i64
      %rounds = layout.load %d, @mag_depot::@rounds : !llvm.ptr -> i64
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      native.irq_restore %fl
      %k = arith.muli %nf, %rounds : i64
      %a = arith.addi %acc, %k : i64
      scf.yield %a : i64
    }
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    // Per-CPU rounds as a work.parallel_reduce (like isr_entry_count_get):
    // the runtime's serial budget keeps the O(CPUs) sum inline.
    %pc = work.parallel_reduce addi %c0 to %ncpu {
    ^bb0(%cpu: i64):
      %pair = func.call @mag_of(%cpu, %c) : (i64, i64) -> !llvm.ptr
      %lp = layout.addr %pair, @mag_pair::@loaded : !llvm.ptr
      %l = llvm.load %lp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %pp = layout.addr %pair, @mag_pair::@prev : !llvm.ptr
      %p = llvm.load %pp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %a = func.call @mag_rounds(%l) : (!llvm.ptr) -> i64
      %b = func.call @mag_rounds(%p) : (!llvm.ptr) -> i64
      %s = arith.addi %a, %b : i64
      work.reduce_yield %s
    }
    %r = arith.addi %indepot, %pc : i64
    return %r : i64
  }

  // Per-cache accounting (header).
  func.func @slab_cache_stat(%c: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %einval = arith.constant -22 : i64
    %nc = layout.constant @SLAB_CACHES
    %okc = arith.cmpi ult, %c, %nc : i64
    %okk = arith.cmpi ule, %k, %c6 : i64
    %ok = arith.andi %okc, %okk : i1
    %r = scf.if %ok -> (i64) {
      %cls = func.call @class_of(%c) : (i64) -> !llvm.ptr
      %nn = layout.constant @MAX_NODES
      %c1n = arith.constant 1 : i64
      %sums:2 = scf.for %node = %c0 to %nn step %c1n iter_args(%as = %c0, %ao = %c0) -> (i64, i64) : i64 {
        %sn = func.call @snode(%c, %node) : (i64, i64) -> !llvm.ptr
        %lk = layout.addr %sn, @slab_node::@slab_lock : !llvm.ptr
        %fl = native.irq_save
        llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
        %sl = layout.load %sn, @slab_node::@slabs : !llvm.ptr -> i64
        %ou = layout.load %sn, @slab_node::@inuse : !llvm.ptr -> i64
        llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
        native.irq_restore %fl
        %s1 = arith.addi %as, %sl : i64
        %o1 = arith.addi %ao, %ou : i64
        scf.yield %s1, %o1 : i64, i64
      }
      %slabs = arith.addi %sums#0, %c0 : i64
      %out = arith.addi %sums#1, %c0 : i64
      %size = layout.load %cls, @slab_class::@size : !llvm.ptr -> i64
      %order = layout.load %cls, @slab_class::@order : !llvm.ptr -> i64
      %per = layout.load %cls, @slab_class::@per_slab : !llvm.ptr -> i64
      %cached0 = func.call @cached_rounds(%c) : (i64) -> i64
      %cached = arith.minsi %cached0, %out : i64
      %ki = arith.index_cast %k : i64 to index
      %v = scf.index_switch %ki -> i64
      case 0 {
        scf.yield %size : i64
      }
      case 1 {
        %u = arith.subi %out, %cached : i64
        scf.yield %u : i64
      }
      case 2 {
        scf.yield %cached : i64
      }
      case 3 {
        %cap = arith.muli %slabs, %per : i64
        %f = arith.subi %cap, %out : i64
        scf.yield %f : i64
      }
      case 4 {
        scf.yield %slabs : i64
      }
      case 5 {
        %sh = arith.addi %order, %c12 : i64
        %b = arith.shli %slabs, %sh : i64
        scf.yield %b : i64
      }
      default {
        // Slab headers, the magazines holding this cache's rounds and the
        // per-CPU magazine slots.
        %hdr = layout.size @slab_hdr
        %h = arith.muli %slabs, %hdr : i64
        %rounds = layout.constant @SLAB_MAG_ROUNDS
        %mb = llvm.call @mag_bytes(%rounds) : (i64) -> i64
        %r1 = arith.constant 1 : i64
        %rm1 = arith.subi %rounds, %r1 : i64
        %c1 = arith.addi %cached, %rm1 : i64
        %mags = arith.divui %c1, %rounds : i64
        %m = arith.muli %mags, %mb : i64
        %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
        %ncpu = llvm.load %cg : !llvm.ptr -> i64
        %ps = layout.size @mag_pair
        %pp = arith.muli %ncpu, %ps : i64
        %t0 = arith.addi %h, %m : i64
        %t = arith.addi %t0, %pp : i64
        scf.yield %t : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Name of cache c ("size class" for the generic classes).
  func.func @slab_cache_name(%c: i64) -> !llvm.ptr {
    %cls = func.call @class_of(%c) : (i64) -> !llvm.ptr
    %n = layout.load %cls, @slab_class::@name : !llvm.ptr -> !llvm.ptr
    return %n : !llvm.ptr
  }
}
