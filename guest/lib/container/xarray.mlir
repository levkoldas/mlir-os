// Radix-tree id map: u64 index -> non-null pointer, after Linux's XArray
// (M. Wilcox, lib/xarray.c, Documentation/core-api/xarray.rst; the radix
// tree it replaced: D. R. Morrison, "PATRICIA", JACM 15(4), 1968, in the
// fixed-fanout form of Linux's lib/radix-tree.c).  Serves ids an allocator
// hands out in increasing order (virtio-gpu resource ids): a lookup is one
// load per level, no hashing and no key comparison, and the tree is only as
// tall as the largest live index needs.
//
// Representation (layouts @xarray, @xa_node in guest/layout/xarray.mlir):
// nodes of 64 slots; a node with shift s resolves index bits [s, s + 6),
// its slots holding child nodes (shift s - 6) or, at shift 0, the entries.
// The root's shift is the smallest multiple of 6 that covers the largest
// index stored: [0, 64 << shift).  Storing a larger index pushes new roots
// above the old one (slot 0); a node whose last slot empties is freed and
// unlinked from its parent, and a root holding only slot 0 is replaced by
// that child, so the height follows the live indices.  No marks, no
// multi-index entries and no RCU publication: every caller serialises the
// map with its own lock (Linux's xa_lock role).
//
// API (xa: an @xarray, zeroed before first use; entries are the caller's):
//   xa_load(xa, index) -> entry | null
//   xa_store(xa, index, entry) -> 0 | -ENOMEM (map unchanged); entry is
//       non-null and replaces any entry at index
//   xa_erase(xa, index) -> the removed entry | null
//   xa_find(xa, from, *index) -> first entry at an index >= from (its
//       index in *index) | null
//   xa_destroy(xa)          frees every node; xa is empty again
//
// Measured (test_xarray_bench, guest/test/lib/container/xarray_test.mlir:
// n live ids 5000 + i, random lookups, ns per lookup, fastest of 15
// rounds, loaded host): the XArray 11.6-12.4 ns from 1 to 4096 ids (two or
// three levels), the Swiss table 22-29 ns, the newest-first list the GPU
// backing records used 1.9 ns at 1 id, 10.7 at 16, 106 at 64, 2.3 us at
// 256 and 64 us at 4096.
//
// Complexity, h = ceil(bits(largest index) / 6) <= 11 levels: load, store
// and erase O(h); xa_find O(h + 64 x empty slots skipped); xa_destroy
// O(nodes).  Space: 528 bytes per node; n consecutive ids take n / 64 leaf
// nodes plus n / 4096 above them.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  func.func private @slotp(%node: !llvm.ptr, %off: i64) -> !llvm.ptr {
    %p = layout.addr %node, @xa_node::@slots[%off] : !llvm.ptr
    return %p : !llvm.ptr
  }

  // Slot index of `index` in a node of shift s.
  func.func private @offset(%index: i64, %s: i64) -> i64 {
    %c63 = arith.constant 63 : i64
    %x = arith.shrui %index, %s : i64
    %o = arith.andi %x, %c63 : i64
    return %o : i64
  }

  // A root of shift s covers index.
  func.func private @covers(%s: i64, %index: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c64 = arith.constant 64 : i64
    %top = arith.addi %s, %c6 : i64
    %all = arith.cmpi uge, %top, %c64 : i64
    %r = scf.if %all -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %hi = arith.shrui %index, %top : i64
      %z = arith.cmpi eq, %hi, %c0 : i64
      scf.yield %z : i1
    }
    return %r : i1
  }

  func.func private @node_new(%s: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @xa_node
    %n = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %n, %null : !llvm.ptr
    scf.if %ok {
      layout.store %s, %n, @xa_node::@shift : i64, !llvm.ptr
    }
    return %n : !llvm.ptr
  }

  func.func @xa_load(%xa: !llvm.ptr, %index: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %xa, @xarray::@head : !llvm.ptr -> !llvm.ptr
    %shift = layout.load %xa, @xarray::@shift : !llvm.ptr -> i64
    %some = llvm.icmp "ne" %head, %null : !llvm.ptr
    %in = func.call @covers(%shift, %index) : (i64, i64) -> i1
    %go = arith.andi %some, %in : i1
    cf.cond_br %go, ^walk(%head : !llvm.ptr), ^ret(%null : !llvm.ptr)
  ^walk(%node: !llvm.ptr):
    %s = layout.load %node, @xa_node::@shift : !llvm.ptr -> i64
    %off = func.call @offset(%index, %s) : (i64, i64) -> i64
    %sp = func.call @slotp(%node, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %e = llvm.load %sp : !llvm.ptr -> !llvm.ptr
    %leaf = arith.cmpi eq, %s, %c0 : i64
    %none = llvm.icmp "eq" %e, %null : !llvm.ptr
    %stop = arith.ori %leaf, %none : i1
    cf.cond_br %stop, ^ret(%e : !llvm.ptr), ^walk(%e : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // Restores the invariants on index's path: empty nodes are freed bottom
  // up and a root holding only slot 0 gives way to that child.  O(h).
  func.func private @cleanup(%xa: !llvm.ptr, %index: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %depth = layout.constant @XA_DEPTH
    %path = llvm.alloca %depth x !llvm.ptr : (i64) -> !llvm.ptr
    %head = layout.load %xa, @xarray::@head : !llvm.ptr -> !llvm.ptr
    cf.br ^collect(%head, %c0 : !llvm.ptr, i64)
  ^collect(%node: !llvm.ptr, %k: i64):
    // path[0, k) holds the existing nodes on index's path, root first.
    %end = llvm.icmp "eq" %node, %null : !llvm.ptr
    cf.cond_br %end, ^up(%k : i64), ^record
  ^record:
    %pp = llvm.getelementptr %path[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    llvm.store %node, %pp : !llvm.ptr, !llvm.ptr
    %k1 = arith.addi %k, %c1 : i64
    %s = layout.load %node, @xa_node::@shift : !llvm.ptr -> i64
    %leaf = arith.cmpi eq, %s, %c0 : i64
    cf.cond_br %leaf, ^up(%k1 : i64), ^child
  ^child:
    %off = func.call @offset(%index, %s) : (i64, i64) -> i64
    %sp = func.call @slotp(%node, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %ch = llvm.load %sp : !llvm.ptr -> !llvm.ptr
    cf.br ^collect(%ch, %k1 : !llvm.ptr, i64)
  ^up(%n: i64):
    %last = arith.subi %n, %c1 : i64
    cf.br ^unlink(%last : i64)
  ^unlink(%i: i64):
    // Below the root: an empty node leaves its parent.
    %below = arith.cmpi sgt, %i, %c0 : i64
    cf.cond_br %below, ^check(%i : i64), ^root
  ^check(%j: i64):
    %np = llvm.getelementptr %path[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %nd = llvm.load %np : !llvm.ptr -> !llvm.ptr
    %cnt = layout.load %nd, @xa_node::@count : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %cnt, %c0 : i64
    cf.cond_br %empty, ^drop(%j, %nd : i64, !llvm.ptr), ^root
  ^drop(%jd: i64, %dead: !llvm.ptr):
    llvm.call @free(%dead) : (!llvm.ptr) -> ()
    %pj = arith.subi %jd, %c1 : i64
    %ppp = llvm.getelementptr %path[%pj] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %par = llvm.load %ppp : !llvm.ptr -> !llvm.ptr
    %ps = layout.load %par, @xa_node::@shift : !llvm.ptr -> i64
    %po = func.call @offset(%index, %ps) : (i64, i64) -> i64
    %psp = func.call @slotp(%par, %po) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %null, %psp : !llvm.ptr, !llvm.ptr
    %pc = layout.load %par, @xa_node::@count : !llvm.ptr -> i64
    %pc1 = arith.subi %pc, %c1 : i64
    layout.store %pc1, %par, @xa_node::@count : i64, !llvm.ptr
    cf.br ^unlink(%pj : i64)
  ^root:
    %h = layout.load %xa, @xarray::@head : !llvm.ptr -> !llvm.ptr
    %hnull = llvm.icmp "eq" %h, %null : !llvm.ptr
    cf.cond_br %hnull, ^ret, ^rootcount
  ^rootcount:
    %rc = layout.load %h, @xa_node::@count : !llvm.ptr -> i64
    %rempty = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %rempty, ^clear, ^shrink(%h : !llvm.ptr)
  ^clear:
    llvm.call @free(%h) : (!llvm.ptr) -> ()
    layout.store %null, %xa, @xarray::@head : !llvm.ptr, !llvm.ptr
    layout.store %c0, %xa, @xarray::@shift : i64, !llvm.ptr
    cf.br ^ret
  ^shrink(%r: !llvm.ptr):
    %rs = layout.load %r, @xa_node::@shift : !llvm.ptr -> i64
    %rcn = layout.load %r, @xa_node::@count : !llvm.ptr -> i64
    %s0p = func.call @slotp(%r, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %s0 = llvm.load %s0p : !llvm.ptr -> !llvm.ptr
    %inner = arith.cmpi ne, %rs, %c0 : i64
    %one = arith.cmpi eq, %rcn, %c1 : i64
    %at0 = llvm.icmp "ne" %s0, %null : !llvm.ptr
    %a = arith.andi %inner, %one : i1
    %can = arith.andi %a, %at0 : i1
    cf.cond_br %can, ^lower, ^ret
  ^lower:
    %ns = arith.subi %rs, %c6 : i64
    layout.store %s0, %xa, @xarray::@head : !llvm.ptr, !llvm.ptr
    layout.store %ns, %xa, @xarray::@shift : i64, !llvm.ptr
    llvm.call @free(%r) : (!llvm.ptr) -> ()
    cf.br ^shrink(%s0 : !llvm.ptr)
  ^ret:
    return
  }

  func.func @xa_store(%xa: !llvm.ptr, %index: i64, %val: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %xa, @xarray::@head : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %head, %null : !llvm.ptr
    cf.cond_br %empty, ^first, ^grow
  ^first:
    // The smallest root shift covering index.
    %sh = scf.while (%s = %c0) : (i64) -> i64 {
      %top = arith.addi %s, %c6 : i64
      %fits = arith.cmpi ult, %top, %c64 : i64
      %more = scf.if %fits -> (i1) {
        %hi = arith.shrui %index, %top : i64
        %nz = arith.cmpi ne, %hi, %c0 : i64
        scf.yield %nz : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%more) %s : i64
    } do {
    ^bb0(%s2: i64):
      %s3 = arith.addi %s2, %c6 : i64
      scf.yield %s3 : i64
    }
    %root = func.call @node_new(%sh) : (i64) -> !llvm.ptr
    %rnull = llvm.icmp "eq" %root, %null : !llvm.ptr
    cf.cond_br %rnull, ^fail, ^setroot
  ^setroot:
    layout.store %root, %xa, @xarray::@head : !llvm.ptr, !llvm.ptr
    layout.store %sh, %xa, @xarray::@shift : i64, !llvm.ptr
    cf.br ^descend(%root : !llvm.ptr)
  ^grow:
    %gh = layout.load %xa, @xarray::@head : !llvm.ptr -> !llvm.ptr
    %gs = layout.load %xa, @xarray::@shift : !llvm.ptr -> i64
    %cov = func.call @covers(%gs, %index) : (i64, i64) -> i1
    cf.cond_br %cov, ^descend(%gh : !llvm.ptr), ^push
  ^push:
    %us = arith.addi %gs, %c6 : i64
    %up = func.call @node_new(%us) : (i64) -> !llvm.ptr
    %unull = llvm.icmp "eq" %up, %null : !llvm.ptr
    cf.cond_br %unull, ^nomem, ^link
  ^link:
    %u0 = func.call @slotp(%up, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %gh, %u0 : !llvm.ptr, !llvm.ptr
    layout.store %c1, %up, @xa_node::@count : i64, !llvm.ptr
    layout.store %up, %xa, @xarray::@head : !llvm.ptr, !llvm.ptr
    layout.store %us, %xa, @xarray::@shift : i64, !llvm.ptr
    cf.br ^grow
  ^descend(%node: !llvm.ptr):
    %s = layout.load %node, @xa_node::@shift : !llvm.ptr -> i64
    %off = func.call @offset(%index, %s) : (i64, i64) -> i64
    %sp = func.call @slotp(%node, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %e = llvm.load %sp : !llvm.ptr -> !llvm.ptr
    %enull = llvm.icmp "eq" %e, %null : !llvm.ptr
    %cnt = layout.load %node, @xa_node::@count : !llvm.ptr -> i64
    %cnt1 = arith.addi %cnt, %c1 : i64
    %leaf = arith.cmpi eq, %s, %c0 : i64
    cf.cond_br %leaf, ^leaf, ^inner
  ^leaf:
    scf.if %enull {
      layout.store %cnt1, %node, @xa_node::@count : i64, !llvm.ptr
    }
    llvm.store %val, %sp : !llvm.ptr, !llvm.ptr
    return %c0 : i64
  ^inner:
    cf.cond_br %enull, ^make, ^descend(%e : !llvm.ptr)
  ^make:
    %cs = arith.subi %s, %c6 : i64
    %ch = func.call @node_new(%cs) : (i64) -> !llvm.ptr
    %cnull = llvm.icmp "eq" %ch, %null : !llvm.ptr
    cf.cond_br %cnull, ^nomem, ^attach
  ^attach:
    llvm.store %ch, %sp : !llvm.ptr, !llvm.ptr
    layout.store %cnt1, %node, @xa_node::@count : i64, !llvm.ptr
    cf.br ^descend(%ch : !llvm.ptr)
  ^nomem:
    // Nodes this call added hold nothing new: cleanup frees them and
    // lowers roots pushed above the old one.
    func.call @cleanup(%xa, %index) : (!llvm.ptr, i64) -> ()
    cf.br ^fail
  ^fail:
    return %enomem : i64
  }

  func.func @xa_erase(%xa: !llvm.ptr, %index: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %xa, @xarray::@head : !llvm.ptr -> !llvm.ptr
    %shift = layout.load %xa, @xarray::@shift : !llvm.ptr -> i64
    %some = llvm.icmp "ne" %head, %null : !llvm.ptr
    %in = func.call @covers(%shift, %index) : (i64, i64) -> i1
    %go = arith.andi %some, %in : i1
    cf.cond_br %go, ^walk(%head : !llvm.ptr), ^ret(%null : !llvm.ptr)
  ^walk(%node: !llvm.ptr):
    %s = layout.load %node, @xa_node::@shift : !llvm.ptr -> i64
    %off = func.call @offset(%index, %s) : (i64, i64) -> i64
    %sp = func.call @slotp(%node, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %e = llvm.load %sp : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %e, %null : !llvm.ptr
    %leaf = arith.cmpi eq, %s, %c0 : i64
    cf.cond_br %none, ^ret(%null : !llvm.ptr), ^next
  ^next:
    cf.cond_br %leaf, ^remove, ^walk(%e : !llvm.ptr)
  ^remove:
    llvm.store %null, %sp : !llvm.ptr, !llvm.ptr
    %cnt = layout.load %node, @xa_node::@count : !llvm.ptr -> i64
    %cnt1 = arith.subi %cnt, %c1 : i64
    layout.store %cnt1, %node, @xa_node::@count : i64, !llvm.ptr
    func.call @cleanup(%xa, %index) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%e : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // First entry at an index >= lo below node, whose indices start at base
  // (lo >= base); its index in *out.
  func.func private @find(%node: !llvm.ptr, %base: i64, %lo: i64, %out: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %node, @xa_node::@shift : !llvm.ptr -> i64
    %rel = arith.subi %lo, %base : i64
    %start = arith.shrui %rel, %s : i64
    %r:2 = scf.while (%off = %start, %res = %null) : (i64, !llvm.ptr) -> (i64, !llvm.ptr) {
      %more = arith.cmpi ult, %off, %c64 : i64
      %none = llvm.icmp "eq" %res, %null : !llvm.ptr
      %go = arith.andi %more, %none : i1
      scf.condition(%go) %off, %res : i64, !llvm.ptr
    } do {
    ^bb0(%o: i64, %x: !llvm.ptr):
      %sp = func.call @slotp(%node, %o) : (!llvm.ptr, i64) -> !llvm.ptr
      %e = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %have = llvm.icmp "ne" %e, %null : !llvm.ptr
      %got = scf.if %have -> (!llvm.ptr) {
        %span = arith.shli %o, %s : i64
        %cb = arith.addi %base, %span : i64
        %leaf = arith.cmpi eq, %s, %c0 : i64
        %v = scf.if %leaf -> (!llvm.ptr) {
          llvm.store %cb, %out : i64, !llvm.ptr
          scf.yield %e : !llvm.ptr
        } else {
          %lo2 = arith.maxui %lo, %cb : i64
          %d = func.call @find(%e, %cb, %lo2, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> !llvm.ptr
          scf.yield %d : !llvm.ptr
        }
        scf.yield %v : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      %o1 = arith.addi %o, %c1 : i64
      scf.yield %o1, %got : i64, !llvm.ptr
    }
    return %r#1 : !llvm.ptr
  }

  func.func @xa_find(%xa: !llvm.ptr, %from: i64, %out: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %xa, @xarray::@head : !llvm.ptr -> !llvm.ptr
    %shift = layout.load %xa, @xarray::@shift : !llvm.ptr -> i64
    %some = llvm.icmp "ne" %head, %null : !llvm.ptr
    %in = func.call @covers(%shift, %from) : (i64, i64) -> i1
    %go = arith.andi %some, %in : i1
    %r = scf.if %go -> (!llvm.ptr) {
      %f = func.call @find(%head, %c0, %from, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> !llvm.ptr
      scf.yield %f : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func private @free_node(%node: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %slots = layout.constant @XA_SLOTS
    %s = layout.load %node, @xa_node::@shift : !llvm.ptr -> i64
    %inner = arith.cmpi ne, %s, %c0 : i64
    scf.if %inner {
      scf.for %o = %c0 to %slots step %c1 : i64 {
        %sp = func.call @slotp(%node, %o) : (!llvm.ptr, i64) -> !llvm.ptr
        %e = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        %have = llvm.icmp "ne" %e, %null : !llvm.ptr
        scf.if %have {
          func.call @free_node(%e) : (!llvm.ptr) -> ()
        }
      }
    }
    llvm.call @free(%node) : (!llvm.ptr) -> ()
    return
  }

  func.func @xa_destroy(%xa: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %xa, @xarray::@head : !llvm.ptr -> !llvm.ptr
    %some = llvm.icmp "ne" %head, %null : !llvm.ptr
    scf.if %some {
      func.call @free_node(%head) : (!llvm.ptr) -> ()
    }
    layout.store %null, %xa, @xarray::@head : !llvm.ptr, !llvm.ptr
    layout.store %c0, %xa, @xarray::@shift : i64, !llvm.ptr
    return
  }
}
