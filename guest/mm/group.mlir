// Lifetime groups (spec 7.5: "group allocations by expected lifetime ...
// immutable assets, large compressed chunks and pinned GPU resources").
//
// Each group is its own TLSF pool (mm/tlsf.mlir) and so its own set of
// naturally aligned 2 MiB areas, which hold nothing but that group's
// blocks:
//   GRP_ASSET   immutable data kept until it is replaced: decoded images
//               the image cache keeps (media/imgcache.mlir) and the image
//               the compositor shows (render/compositor.mlir)
//   GRP_CHUNK   large compressed chunks, written once and then only read
//               until dropped: the deflate chunks of the resize job
//               (apps/cmd_resize.mlir)
//   GRP_PINNED  buffers a device holds for as long as a resource lives:
//               virtio-gpu resource backings (virtio/gpu.mlir)
// Why: an area goes back to the page allocator only when every block in
// it is free (tlsf.mlir keeps one spare area per pool).  Mixed with
// request-temporary buffers in the shared pool (alloc_var), every
// long-lived block would keep its whole 2 MiB area, and with it a
// large-page candidate, out of reach after the temporaries are gone
// (test_grp_areas measures exactly that: the shared pool returns its areas
// once the temporaries are freed only when the assets live in their
// group).  Requests above GRP_MAX (1 MiB) take whole page blocks
// (alloc), which are their own pageblocks from 2 MiB on.  Blocks are
// freed with free(), which finds the area and so the pool.
// Costs: TLSF's O(1) per operation plus an area allocation when a group
// grows; space: TLSF's per-block header and at most one spare area per
// group.
//
//   grp_alloc(group, n) -> p | null            not cleared
//   grp_alloc_zeroed(group, n) -> p | null
//   grp_pool(group) -> the group's TLSF pool   (tlsf_stat, `mem pools`)
module {
  llvm.mlir.global internal @groups(dense<0> : tensor<816xi64>) {alignment = 64 : i64} : !llvm.array<816 x i64>
  llvm.func @tlsf_alloc(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @zero_bulk(!llvm.ptr, i64)
  llvm.func @heap_drain_all()
  llvm.func @sched_may_block() -> i1
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.mlir.global internal constant @msg_group("group: no such lifetime group\00")

  func.func @grp_pool(%g: i64) -> !llvm.ptr {
    %n = layout.constant @GRP_COUNT
    %ok = arith.cmpi ult, %g, %n : i64
    scf.if %ok {
    } else {
      %m = llvm.mlir.addressof @msg_group : !llvm.ptr
      llvm.call @r0_panic(%m, %g) : (!llvm.ptr, i64) -> ()
    }
    %base = llvm.mlir.addressof @groups : !llvm.ptr
    %sz = layout.size @tlsf_pool
    %o = arith.muli %g, %sz : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @grp_alloc(%g: i64, %n: i64) -> !llvm.ptr {
    %max = layout.constant @GRP_MAX
    %pool = func.call @grp_pool(%g) : (i64) -> !llvm.ptr
    %small = arith.cmpi ule, %n, %max : i64
    %r = scf.if %small -> (!llvm.ptr) {
      %p = llvm.call @tlsf_alloc(%pool, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %none = llvm.icmp "eq" %p, %z : !llvm.ptr
      // As alloc_var: drain the per-CPU caches once before failing.
      %q = scf.if %none -> (!llvm.ptr) {
        %may = llvm.call @sched_may_block() : () -> i1
        %q1 = scf.if %may -> (!llvm.ptr) {
          llvm.call @heap_drain_all() : () -> ()
          %q2 = llvm.call @tlsf_alloc(%pool, %n) : (!llvm.ptr, i64) -> !llvm.ptr
          scf.yield %q2 : !llvm.ptr
        } else {
          scf.yield %z : !llvm.ptr
        }
        scf.yield %q1 : !llvm.ptr
      } else {
        scf.yield %p : !llvm.ptr
      }
      scf.yield %q : !llvm.ptr
    } else {
      %p = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @grp_alloc_zeroed(%g: i64, %n: i64) -> !llvm.ptr {
    %p = func.call @grp_alloc(%g, %n) : (i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      llvm.call @zero_bulk(%p, %n) : (!llvm.ptr, i64) -> ()
    }
    return %p : !llvm.ptr
  }
}
