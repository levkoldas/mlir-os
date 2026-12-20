// Transient render-target arena: the per-frame memory of targets that
// live only between two passes of the frame's render graph
// (render/rendergraph.mlir).  Targets whose pass intervals do not overlap
// share memory (resource aliasing in a frame graph: O'Donnell, GDC 2017).
//
// An arena is an allocated object (@scratch_arena in
// guest/layout/render.mlir): a growable array of requests (@scratch_req:
// size, first and last pass position, offset) and one backing block that
// only grows.  A frame resets the arena, records its targets, commits once
// and then takes their addresses; a frame whose layout fits the block
// allocates nothing.
//
// Placement is the greedy-by-size offset calculation of Pisarchyk & Lee,
// "Efficient Memory Management for Deep Neural Net Inference" (2020): the
// requests in decreasing size, each at the lowest offset where it overlaps
// no already placed request whose pass interval intersects its own (a
// first-fit sweep over the placed requests kept sorted by offset).  Sizes
// are rounded up to 64 bytes, so every target is cache-line aligned within
// the block.  O(k^2) for k requests per commit.
//
//   sa_new() -> arena | null        sa_free(a)
//   sa_reset(a)                      forgets the requests (keeps memory)
//   sa_request(a, bytes, first, last) -> handle (0, 1, ...) | -EINVAL
//       (bytes < 1 or last < first) | -ENOMEM: a target used by the passes
//       at positions first..last (inclusive)
//   sa_commit(a) -> bytes of the block | -ENOMEM: places every request
//       and makes the block at least that large
//   sa_ptr(a, handle) -> the target's memory (valid after sa_commit until
//       the next sa_commit or sa_free; contents undefined)
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  func.func private @req(%a: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @scratch_req
    %rs = layout.load %a, @scratch_arena::@reqs : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %i, %sz : i64
    %r = llvm.getelementptr %rs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %r : !llvm.ptr
  }
  func.func private @slot(%a: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %os = layout.load %a, @scratch_arena::@sorted : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %os[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func @sa_new() -> !llvm.ptr {
    %sz = layout.size @scratch_arena
    %a = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    return %a : !llvm.ptr
  }

  func.func @sa_free(%a: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %rs = layout.load %a, @scratch_arena::@reqs : !llvm.ptr -> !llvm.ptr
    %os = layout.load %a, @scratch_arena::@sorted : !llvm.ptr -> !llvm.ptr
    %bs = layout.load %a, @scratch_arena::@base : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%rs) : (!llvm.ptr) -> ()
    llvm.call @free(%os) : (!llvm.ptr) -> ()
    llvm.call @free(%bs) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return
  }

  func.func @sa_reset(%a: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %a, @scratch_arena::@count : i64, !llvm.ptr
    return
  }

  func.func @sa_request(%a: !llvm.ptr, %bytes: i64, %first: i64, %last: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %m64 = arith.constant -64 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %v0 = arith.cmpi sge, %bytes, %c1 : i64
    %v1 = arith.cmpi sle, %first, %last : i64
    %valid = arith.andi %v0, %v1 : i1
    cf.cond_br %valid, ^room, ^bad
  ^room:
    %n = layout.load %a, @scratch_arena::@count : !llvm.ptr -> i64
    %cap = layout.load %a, @scratch_arena::@cap : !llvm.ptr -> i64
    %full = arith.cmpi sge, %n, %cap : i64
    cf.cond_br %full, ^grow, ^add
  ^grow:
    // Requests and the sorted index array grow together (doubling).
    %d = arith.muli %cap, %c2 : i64
    %ncap = arith.maxsi %d, %c16 : i64
    %rsz = layout.size @scratch_req
    %rb = arith.muli %ncap, %rsz : i64
    %ob = arith.muli %ncap, %c8 : i64
    %nr = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
    %no = llvm.call @alloc(%ob) : (i64) -> !llvm.ptr
    %fr = llvm.icmp "eq" %nr, %z : !llvm.ptr
    %fo = llvm.icmp "eq" %no, %z : !llvm.ptr
    %fail = arith.ori %fr, %fo : i1
    cf.cond_br %fail, ^nomem(%nr, %no : !llvm.ptr, !llvm.ptr), ^move
  ^move:
    %rs = layout.load %a, @scratch_arena::@reqs : !llvm.ptr -> !llvm.ptr
    %os = layout.load %a, @scratch_arena::@sorted : !llvm.ptr -> !llvm.ptr
    %had = llvm.icmp "ne" %rs, %z : !llvm.ptr
    scf.if %had {
      %ub = arith.muli %n, %rsz : i64
      %cp = llvm.call @memcpy(%nr, %rs, %ub) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @free(%rs) : (!llvm.ptr) -> ()
      llvm.call @free(%os) : (!llvm.ptr) -> ()
    }
    layout.store %nr, %a, @scratch_arena::@reqs : !llvm.ptr, !llvm.ptr
    layout.store %no, %a, @scratch_arena::@sorted : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %a, @scratch_arena::@cap : i64, !llvm.ptr
    cf.br ^add
  ^add:
    %r = func.call @req(%a, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %b63 = arith.addi %bytes, %c63 : i64
    %size = arith.andi %b63, %m64 : i64
    layout.store %size, %r, @scratch_req::@size : i64, !llvm.ptr
    layout.store %first, %r, @scratch_req::@first : i64, !llvm.ptr
    layout.store %last, %r, @scratch_req::@last : i64, !llvm.ptr
    layout.store %c0, %r, @scratch_req::@offset : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %a, @scratch_arena::@count : i64, !llvm.ptr
    return %n : i64
  ^bad:
    return %einval : i64
  ^nomem(%p1: !llvm.ptr, %p2: !llvm.ptr):
    llvm.call @free(%p1) : (!llvm.ptr) -> ()
    llvm.call @free(%p2) : (!llvm.ptr) -> ()
    return %enomem : i64
  }

  // Lowest offset for request i among the `placed` requests listed in the
  // sorted array by increasing offset: sweep them, skipping those whose
  // pass interval misses i's, and stop at the first gap that fits.
  func.func private @fit(%a: !llvm.ptr, %i: i64, %placed: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = func.call @req(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %size = layout.load %r, @scratch_req::@size : !llvm.ptr -> i64
    %first = layout.load %r, @scratch_req::@first : !llvm.ptr -> i64
    %last = layout.load %r, @scratch_req::@last : !llvm.ptr -> i64
    %w:2 = scf.while (%j = %c0, %cur = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %j, %placed : i64
      %found = scf.if %more -> (i1) {
        %sp = func.call @slot(%a, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %k = llvm.load %sp : !llvm.ptr -> i64
        %q = func.call @req(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %qo = layout.load %q, @scratch_req::@offset : !llvm.ptr -> i64
        %end = arith.addi %cur, %size : i64
        %fits = arith.cmpi sle, %end, %qo : i64
        %qf = layout.load %q, @scratch_req::@first : !llvm.ptr -> i64
        %ql = layout.load %q, @scratch_req::@last : !llvm.ptr -> i64
        %o0 = arith.cmpi sle, %qf, %last : i64
        %o1 = arith.cmpi sle, %first, %ql : i64
        %live = arith.andi %o0, %o1 : i1
        // The gap before the next live request holds i.
        %hit = arith.andi %live, %fits : i1
        scf.yield %hit : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %true = arith.constant true
      %notfound = arith.xori %found, %true : i1
      %cont = arith.andi %more, %notfound : i1
      scf.condition(%cont) %j, %cur : i64, i64
    } do {
    ^bb0(%j: i64, %cur: i64):
      %sp = func.call @slot(%a, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = llvm.load %sp : !llvm.ptr -> i64
      %q = func.call @req(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %qo = layout.load %q, @scratch_req::@offset : !llvm.ptr -> i64
      %qs = layout.load %q, @scratch_req::@size : !llvm.ptr -> i64
      %qf = layout.load %q, @scratch_req::@first : !llvm.ptr -> i64
      %ql = layout.load %q, @scratch_req::@last : !llvm.ptr -> i64
      %o0 = arith.cmpi sle, %qf, %last : i64
      %o1 = arith.cmpi sle, %first, %ql : i64
      %live = arith.andi %o0, %o1 : i1
      %qe = arith.addi %qo, %qs : i64
      %past = arith.maxsi %cur, %qe : i64
      %ncur = arith.select %live, %past, %cur : i64
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1, %ncur : i64, i64
    }
    return %w#1 : i64
  }

  func.func @sa_commit(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %a, @scratch_arena::@count : !llvm.ptr -> i64
    // Request order by decreasing size (insertion sort into the sorted
    // array, ties by index), used as the placement order...
    %bysize = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %ri = func.call @req(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %si = layout.load %ri, @scratch_req::@size : !llvm.ptr -> i64
      %pos = scf.while (%j = %i) : (i64) -> i64 {
        %pos0 = arith.cmpi sgt, %j, %c0 : i64
        %shift = scf.if %pos0 -> (i1) {
          %j1 = arith.subi %j, %c1 : i64
          %pp = llvm.getelementptr %bysize[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %k = llvm.load %pp : !llvm.ptr -> i64
          %rk = func.call @req(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          %sk = layout.load %rk, @scratch_req::@size : !llvm.ptr -> i64
          %smaller = arith.cmpi slt, %sk, %si : i64
          scf.yield %smaller : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%shift) %j : i64
      } do {
      ^bb0(%j: i64):
        %j1 = arith.subi %j, %c1 : i64
        %src = llvm.getelementptr %bysize[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %dst = llvm.getelementptr %bysize[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %k = llvm.load %src : !llvm.ptr -> i64
        llvm.store %k, %dst : i64, !llvm.ptr
        scf.yield %j1 : i64
      }
      %at = llvm.getelementptr %bysize[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %i, %at : i64, !llvm.ptr
    }
    // ... then each is placed by the sweep and inserted into the sorted
    // array (by offset) of the placed ones.
    %top = scf.for %t = %c0 to %n step %c1 iter_args(%hw = %c0) -> (i64) : i64 {
      %bp = llvm.getelementptr %bysize[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %i = llvm.load %bp : !llvm.ptr -> i64
      %off = func.call @fit(%a, %i, %t) : (!llvm.ptr, i64, i64) -> i64
      %ri = func.call @req(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %off, %ri, @scratch_req::@offset : i64, !llvm.ptr
      %pos = scf.while (%j = %t) : (i64) -> i64 {
        %pos0 = arith.cmpi sgt, %j, %c0 : i64
        %shift = scf.if %pos0 -> (i1) {
          %j1 = arith.subi %j, %c1 : i64
          %sp = func.call @slot(%a, %j1) : (!llvm.ptr, i64) -> !llvm.ptr
          %k = llvm.load %sp : !llvm.ptr -> i64
          %rk = func.call @req(%a, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          %ok = layout.load %rk, @scratch_req::@offset : !llvm.ptr -> i64
          %after = arith.cmpi sgt, %ok, %off : i64
          scf.yield %after : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%shift) %j : i64
      } do {
      ^bb0(%j: i64):
        %j1 = arith.subi %j, %c1 : i64
        %src = func.call @slot(%a, %j1) : (!llvm.ptr, i64) -> !llvm.ptr
        %dst = func.call @slot(%a, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %k = llvm.load %src : !llvm.ptr -> i64
        llvm.store %k, %dst : i64, !llvm.ptr
        scf.yield %j1 : i64
      }
      %at = func.call @slot(%a, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %i, %at : i64, !llvm.ptr
      %si = layout.load %ri, @scratch_req::@size : !llvm.ptr -> i64
      %end = arith.addi %off, %si : i64
      %hw1 = arith.maxsi %hw, %end : i64
      scf.yield %hw1 : i64
    }
    %have = layout.load %a, @scratch_arena::@base_size : !llvm.ptr -> i64
    %fits = arith.cmpi sle, %top, %have : i64
    cf.cond_br %fits, ^ok(%top : i64), ^grow
  ^grow:
    %old = layout.load %a, @scratch_arena::@base : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    %nb = llvm.call @alloc(%top) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %nb, %z : !llvm.ptr
    %got = arith.select %none, %c0, %top : i64
    layout.store %nb, %a, @scratch_arena::@base : !llvm.ptr, !llvm.ptr
    layout.store %got, %a, @scratch_arena::@base_size : i64, !llvm.ptr
    cf.cond_br %none, ^fail, ^ok(%top : i64)
  ^ok(%r: i64):
    return %r : i64
  ^fail:
    return %enomem : i64
  }

  func.func @sa_ptr(%a: !llvm.ptr, %h: i64) -> !llvm.ptr {
    %r = func.call @req(%a, %h) : (!llvm.ptr, i64) -> !llvm.ptr
    %off = layout.load %r, @scratch_req::@offset : !llvm.ptr -> i64
    %b = layout.load %a, @scratch_arena::@base : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %b[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
}
