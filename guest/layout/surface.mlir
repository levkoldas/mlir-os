// render/surface.mlir: a producer surface.  @img holds its two buffers
// (ARGB scene images) and @snap the snapshot scene each buffer shows;
// @scene is the producer's retained scene.  @newest, @pending and @shown
// are buffer indices (-1: none) under @lock: the newest committed, the
// one committed but not latched yet, the one the compositor shows.  @free
// is a wait object (sched/wait.mlir, 32 B) signalled when a buffer
// becomes free.  @notify(@notify_ctx) runs after each commit.  Damage
// trackers (render/dirty.mlir, in surface pixels): @damage the damage of
// the pending commit, @stale[i] the region buffer i lacks of the newest
// commit, @upload[i] the region of buffer i's texture to draw from
// @snap[i] on the GPU, @cpu[i] the region of its pixels to draw from
// @snap[i] on the CPU.  @commits counts the commits published, @latched
// the commits the compositor latched (the newest one at its last latch),
// both under @lock.
module {
  layout.struct @surf expect_size 4088 {
    layout.field @refs : i64
    layout.field @width : i64
    layout.field @height : i64
    layout.field @opaque : i64
    layout.field @lock : i64
    layout.field @newest : i64
    layout.field @pending : i64
    layout.field @shown : i64
    layout.field @notify : !llvm.ptr
    layout.field @notify_ctx : !llvm.ptr
    layout.field @img : !llvm.ptr count 2
    layout.field @free : i64 count 4
    layout.field @damage : @dirty
    layout.field @stale : @dirty count 2
    layout.field @upload : @dirty count 2
    layout.field @scene : !llvm.ptr
    layout.field @snap : !llvm.ptr count 2
    layout.field @cpu : @dirty count 2
    layout.field @commits : i64
    layout.field @latched : i64
  }
}
