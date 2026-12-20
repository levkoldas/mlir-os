// Render graph: the passes of one frame and their dependencies, put in an
// execution schedule of levels (a frame graph, as in Y. O'Donnell,
// "FrameGraph: Extensible Rendering Architecture in Frostbite", GDC 2017).
// The frame renderer (render/frame.mlir) declares its passes each frame
// (drop-shadow mask, downsample and blur passes, effect-group layer and
// effect passes, then the tile pass that reads them), schedules them and
// runs each level's passes concurrently (they are independent by
// construction), level after level; the levels are the lifetimes its
// transient targets are allocated by (render/scratchalloc.mlir), so
// targets of passes that may run at once never share memory.
//
// A graph is an allocated object (@rendergraph in guest/layout/render.mlir)
// with growable arrays of passes (@rg_pass: caller's kind and argument,
// in-degree, head of its out-edge list, level) and edges (@rg_edge: a
// singly linked out-list per pass), the order and the level starts.
// rg_reset keeps the memory, so a frame that declares no more passes and
// edges than an earlier one allocates nothing.
//
// Order: level-synchronous Kahn's algorithm (A. B. Kahn, "Topological
// sorting of large networks", CACM 1962), the breadth-first wavefront
// form of parallel list scheduling: level 0 holds the passes without
// predecessors (increasing id order), level k + 1 the passes whose last
// predecessor is in level k (also in increasing id order, so the schedule
// does not depend on the order of rg_dep calls), so a pass's level is the
// length of the longest dependency chain ending at it and the number of
// levels is the graph's critical path (its span).  O(passes + edges) time
// plus O(w^2) per level of w passes for its ordering (frame graphs have a
// few passes per level).
//
//   rg_new() -> graph | null        rg_free(g)
//   rg_reset(g)                      forgets every pass and edge
//   rg_add(g, kind, arg) -> pass id (0, 1, ...) | -ENOMEM
//   rg_dep(g, before, after) -> 0 | -EINVAL (bad id) | -ENOMEM: `after`
//       runs after `before`
//   rg_schedule(g) -> passes | -ELOOP when the dependencies have a cycle
//   rg_at(g, i) -> the pass at position i of the last schedule (levels
//       in order, each level's passes contiguous)
//   rg_levels(g) -> levels of the last schedule
//   rg_level_start(g, l) -> position of level l's first pass (l = levels:
//       the number of passes)
//   rg_pos(g, p) -> level of pass p in the last schedule
//   rg_kind(g, p), rg_arg(g, p) -> the values given to rg_add
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  func.func private @pass(%g: !llvm.ptr, %p: i64) -> !llvm.ptr {
    %sz = layout.size @rg_pass
    %ps = layout.load %g, @rendergraph::@passes : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %p, %sz : i64
    %r = llvm.getelementptr %ps[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %r : !llvm.ptr
  }
  func.func private @edge(%g: !llvm.ptr, %e: i64) -> !llvm.ptr {
    %sz = layout.size @rg_edge
    %es = layout.load %g, @rendergraph::@edges : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %e, %sz : i64
    %r = llvm.getelementptr %es[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %r : !llvm.ptr
  }
  func.func private @word(%a: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Grows an array of `used` records of `rsz` bytes to at least `need`
  // records (doubling, at least 16).  Returns the (new) array and
  // capacity; null array when the allocation fails (the old one is kept).
  func.func private @grow(%old: !llvm.ptr, %cap: i64, %used: i64, %need: i64, %rsz: i64) -> (!llvm.ptr, i64) {
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fits = arith.cmpi sle, %need, %cap : i64
    cf.cond_br %fits, ^same, ^grow
  ^same:
    return %old, %cap : !llvm.ptr, i64
  ^grow:
    %d = arith.muli %cap, %c2 : i64
    %d1 = arith.maxsi %d, %c16 : i64
    %ncap = arith.maxsi %d1, %need : i64
    %bytes = arith.muli %ncap, %rsz : i64
    %n = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %n, %z : !llvm.ptr
    cf.cond_br %none, ^fail, ^copy
  ^fail:
    return %z, %cap : !llvm.ptr, i64
  ^copy:
    %ub = arith.muli %used, %rsz : i64
    %had = llvm.icmp "ne" %old, %z : !llvm.ptr
    scf.if %had {
      %cp = llvm.call @memcpy(%n, %old, %ub) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @free(%old) : (!llvm.ptr) -> ()
    }
    return %n, %ncap : !llvm.ptr, i64
  }

  func.func @rg_new() -> !llvm.ptr {
    %sz = layout.size @rendergraph
    %g = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    return %g : !llvm.ptr
  }

  func.func @rg_free(%g: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %ps = layout.load %g, @rendergraph::@passes : !llvm.ptr -> !llvm.ptr
    %es = layout.load %g, @rendergraph::@edges : !llvm.ptr -> !llvm.ptr
    %os = layout.load %g, @rendergraph::@order : !llvm.ptr -> !llvm.ptr
    %ss = layout.load %g, @rendergraph::@stack : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%ps) : (!llvm.ptr) -> ()
    llvm.call @free(%es) : (!llvm.ptr) -> ()
    llvm.call @free(%os) : (!llvm.ptr) -> ()
    llvm.call @free(%ss) : (!llvm.ptr) -> ()
    llvm.call @free(%g) : (!llvm.ptr) -> ()
    return
  }

  func.func @rg_reset(%g: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %g, @rendergraph::@npass : i64, !llvm.ptr
    layout.store %c0, %g, @rendergraph::@nedge : i64, !llvm.ptr
    return
  }

  func.func @rg_add(%g: !llvm.ptr, %kind: i64, %arg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %g, @rendergraph::@npass : !llvm.ptr -> i64
    %cap = layout.load %g, @rendergraph::@cap_pass : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    %room = arith.cmpi sle, %n1, %cap : i64
    cf.cond_br %room, ^add, ^grow
  ^grow:
    // Passes, order and stack grow together (one word per pass each).
    %psz = layout.size @rg_pass
    %ps = layout.load %g, @rendergraph::@passes : !llvm.ptr -> !llvm.ptr
    %np, %ncap = func.call @grow(%ps, %cap, %n, %n1, %psz) : (!llvm.ptr, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    %f1 = llvm.icmp "eq" %np, %z : !llvm.ptr
    cf.cond_br %f1, ^nomem, ^order
  ^order:
    layout.store %np, %g, @rendergraph::@passes : !llvm.ptr, !llvm.ptr
    %os = layout.load %g, @rendergraph::@order : !llvm.ptr -> !llvm.ptr
    %no, %oc = func.call @grow(%os, %cap, %c0, %ncap, %c8) : (!llvm.ptr, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    %f2 = llvm.icmp "eq" %no, %z : !llvm.ptr
    cf.cond_br %f2, ^nomem, ^stack
  ^stack:
    layout.store %no, %g, @rendergraph::@order : !llvm.ptr, !llvm.ptr
    %ss = layout.load %g, @rendergraph::@stack : !llvm.ptr -> !llvm.ptr
    %ncap1 = arith.addi %ncap, %c1 : i64
    %ns, %sc = func.call @grow(%ss, %cap, %c0, %ncap1, %c8) : (!llvm.ptr, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    %f3 = llvm.icmp "eq" %ns, %z : !llvm.ptr
    cf.cond_br %f3, ^nomem, ^grown
  ^grown:
    layout.store %ns, %g, @rendergraph::@stack : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %g, @rendergraph::@cap_pass : i64, !llvm.ptr
    cf.br ^add
  ^add:
    %p = func.call @pass(%g, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %kind, %p, @rg_pass::@kind : i64, !llvm.ptr
    layout.store %arg, %p, @rg_pass::@arg : i64, !llvm.ptr
    layout.store %c0, %p, @rg_pass::@indeg : i64, !llvm.ptr
    layout.store %cm1, %p, @rg_pass::@head : i64, !llvm.ptr
    layout.store %cm1, %p, @rg_pass::@pos : i64, !llvm.ptr
    layout.store %n1, %g, @rendergraph::@npass : i64, !llvm.ptr
    return %n : i64
  ^nomem:
    return %enomem : i64
  }

  func.func @rg_dep(%g: !llvm.ptr, %before: i64, %after: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %g, @rendergraph::@npass : !llvm.ptr -> i64
    %b0 = arith.cmpi sge, %before, %c0 : i64
    %b1 = arith.cmpi slt, %before, %n : i64
    %a0 = arith.cmpi sge, %after, %c0 : i64
    %a1 = arith.cmpi slt, %after, %n : i64
    %vb = arith.andi %b0, %b1 : i1
    %va = arith.andi %a0, %a1 : i1
    %valid = arith.andi %vb, %va : i1
    cf.cond_br %valid, ^room, ^bad
  ^room:
    %m = layout.load %g, @rendergraph::@nedge : !llvm.ptr -> i64
    %cap = layout.load %g, @rendergraph::@cap_edge : !llvm.ptr -> i64
    %m1 = arith.addi %m, %c1 : i64
    %fits = arith.cmpi sle, %m1, %cap : i64
    cf.cond_br %fits, ^add, ^grow
  ^grow:
    %esz = layout.size @rg_edge
    %es = layout.load %g, @rendergraph::@edges : !llvm.ptr -> !llvm.ptr
    %ne, %ncap = func.call @grow(%es, %cap, %m, %m1, %esz) : (!llvm.ptr, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    %f = llvm.icmp "eq" %ne, %z : !llvm.ptr
    cf.cond_br %f, ^nomem, ^grown
  ^grown:
    layout.store %ne, %g, @rendergraph::@edges : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %g, @rendergraph::@cap_edge : i64, !llvm.ptr
    cf.br ^add
  ^add:
    %e = func.call @edge(%g, %m) : (!llvm.ptr, i64) -> !llvm.ptr
    %pb = func.call @pass(%g, %before) : (!llvm.ptr, i64) -> !llvm.ptr
    %pa = func.call @pass(%g, %after) : (!llvm.ptr, i64) -> !llvm.ptr
    %head = layout.load %pb, @rg_pass::@head : !llvm.ptr -> i64
    layout.store %after, %e, @rg_edge::@to : i64, !llvm.ptr
    layout.store %head, %e, @rg_edge::@next : i64, !llvm.ptr
    layout.store %m, %pb, @rg_pass::@head : i64, !llvm.ptr
    %d = layout.load %pa, @rg_pass::@indeg : !llvm.ptr -> i64
    %d1 = arith.addi %d, %c1 : i64
    layout.store %d1, %pa, @rg_pass::@indeg : i64, !llvm.ptr
    layout.store %m1, %g, @rendergraph::@nedge : i64, !llvm.ptr
    return %c0 : i64
  ^bad:
    return %einval : i64
  ^nomem:
    return %enomem : i64
  }

  func.func @rg_schedule(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eloop = arith.constant -40 : i64
    %n = layout.load %g, @rendergraph::@npass : !llvm.ptr -> i64
    %order = layout.load %g, @rendergraph::@order : !llvm.ptr -> !llvm.ptr
    %starts = layout.load %g, @rendergraph::@stack : !llvm.ptr -> !llvm.ptr
    // Level 0: the passes without predecessors, in increasing id order.
    %tail0 = scf.for %p = %c0 to %n step %c1 iter_args(%tail = %c0) -> (i64) : i64 {
      %r = func.call @pass(%g, %p) : (!llvm.ptr, i64) -> !llvm.ptr
      %d = layout.load %r, @rg_pass::@indeg : !llvm.ptr -> i64
      %ready = arith.cmpi eq, %d, %c0 : i64
      %t1 = scf.if %ready -> (i64) {
        %op = func.call @word(%order, %tail) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %p, %op : i64, !llvm.ptr
        %tn = arith.addi %tail, %c1 : i64
        scf.yield %tn : i64
      } else {
        scf.yield %tail : i64
      }
      scf.yield %t1 : i64
    }
    // Each level's passes (order[head, end)) release their successors;
    // the in-degree words count down, and a pass whose count reaches 0
    // joins the next level.
    %fin:3 = scf.while (%head = %c0, %tail = %tail0, %lv = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi slt, %head, %tail : i64
      scf.condition(%more) %head, %tail, %lv : i64, i64, i64
    } do {
    ^bb0(%head: i64, %tail: i64, %lv: i64):
      %sp = func.call @word(%starts, %lv) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %head, %sp : i64, !llvm.ptr
      %ntail = scf.for %i = %head to %tail step %c1 iter_args(%tl = %tail) -> (i64) : i64 {
        %op = func.call @word(%order, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %p = llvm.load %op : !llvm.ptr -> i64
        %r = func.call @pass(%g, %p) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %lv, %r, @rg_pass::@pos : i64, !llvm.ptr
        %eh = layout.load %r, @rg_pass::@head : !llvm.ptr -> i64
        %w:2 = scf.while (%e = %eh, %tp = %tl) : (i64, i64) -> (i64, i64) {
          %live = arith.cmpi sge, %e, %c0 : i64
          scf.condition(%live) %e, %tp : i64, i64
        } do {
        ^bb1(%e: i64, %tp: i64):
          %er = func.call @edge(%g, %e) : (!llvm.ptr, i64) -> !llvm.ptr
          %to = layout.load %er, @rg_edge::@to : !llvm.ptr -> i64
          %nx = layout.load %er, @rg_edge::@next : !llvm.ptr -> i64
          %tr = func.call @pass(%g, %to) : (!llvm.ptr, i64) -> !llvm.ptr
          %d = layout.load %tr, @rg_pass::@indeg : !llvm.ptr -> i64
          %d1 = arith.subi %d, %c1 : i64
          layout.store %d1, %tr, @rg_pass::@indeg : i64, !llvm.ptr
          %ready = arith.cmpi eq, %d1, %c0 : i64
          %tp1 = scf.if %ready -> (i64) {
            %np = func.call @word(%order, %tp) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %to, %np : i64, !llvm.ptr
            %tn = arith.addi %tp, %c1 : i64
            scf.yield %tn : i64
          } else {
            scf.yield %tp : i64
          }
          scf.yield %nx, %tp1 : i64, i64
        }
        scf.yield %w#1 : i64
      }
      // The next level in increasing id order (as level 0), so the
      // schedule does not depend on the order the edges were added in:
      // insertion sort, O(width^2) per level.
      %nstart = arith.addi %tail, %c1 : i64
      scf.for %i = %nstart to %ntail step %c1 : i64 {
        %ip = func.call @word(%order, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %x = llvm.load %ip : !llvm.ptr -> i64
        %j = scf.while (%j = %i) : (i64) -> i64 {
          %above = arith.cmpi sgt, %j, %tail : i64
          %go = scf.if %above -> (i1) {
            %jm = arith.subi %j, %c1 : i64
            %pp = func.call @word(%order, %jm) : (!llvm.ptr, i64) -> !llvm.ptr
            %y = llvm.load %pp : !llvm.ptr -> i64
            %gt = arith.cmpi sgt, %y, %x : i64
            scf.yield %gt : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%go) %j : i64
        } do {
        ^bb0(%j: i64):
          %jm = arith.subi %j, %c1 : i64
          %pp = func.call @word(%order, %jm) : (!llvm.ptr, i64) -> !llvm.ptr
          %y = llvm.load %pp : !llvm.ptr -> i64
          %jp = func.call @word(%order, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %y, %jp : i64, !llvm.ptr
          scf.yield %jm : i64
        }
        %dp = func.call @word(%order, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %x, %dp : i64, !llvm.ptr
      }
      %lv1 = arith.addi %lv, %c1 : i64
      scf.yield %tail, %ntail, %lv1 : i64, i64, i64
    }
    %ep = func.call @word(%starts, %fin#2) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %fin#1, %ep : i64, !llvm.ptr
    layout.store %fin#2, %g, @rendergraph::@nlevels : i64, !llvm.ptr
    // Passes left unplaced sit on a cycle.
    %all = arith.cmpi eq, %fin#1, %n : i64
    %r = arith.select %all, %n, %eloop : i64
    return %r : i64
  }

  func.func @rg_levels(%g: !llvm.ptr) -> i64 {
    %v = layout.load %g, @rendergraph::@nlevels : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @rg_level_start(%g: !llvm.ptr, %l: i64) -> i64 {
    %starts = layout.load %g, @rendergraph::@stack : !llvm.ptr -> !llvm.ptr
    %p = func.call @word(%starts, %l) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @rg_at(%g: !llvm.ptr, %i: i64) -> i64 {
    %order = layout.load %g, @rendergraph::@order : !llvm.ptr -> !llvm.ptr
    %p = func.call @word(%order, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @rg_pos(%g: !llvm.ptr, %p: i64) -> i64 {
    %r = func.call @pass(%g, %p) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = layout.load %r, @rg_pass::@pos : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @rg_kind(%g: !llvm.ptr, %p: i64) -> i64 {
    %r = func.call @pass(%g, %p) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = layout.load %r, @rg_pass::@kind : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @rg_arg(%g: !llvm.ptr, %p: i64) -> i64 {
    %r = func.call @pass(%g, %p) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = layout.load %r, @rg_pass::@arg : !llvm.ptr -> i64
    return %v : i64
  }
}
