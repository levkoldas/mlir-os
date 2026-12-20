// Meshing pool records (guest/mm/mesh.mlir).
module {
  // Virtual region of the pool's spans: PML4 slot 254, just below the
  // kernel-stack region (guest/layout/kstack.mlir), above every identity
  // mapping.  MESH_PAGES 4 KiB spans (64 MiB), mapped through page tables
  // in .bss (mm/paging.mlir @mesh_pt).
  layout.const @MESH_BASE = 139637976727552
  layout.const @MESH_PAGES = 16384
  layout.const @MESH_CLASSES = 12
  layout.const @MESH_MAX_ALIAS = 4     // virtual spans sharing one frame
  layout.const @MESH_BATCH = 32        // pairs meshed per shootdown round
  layout.const @MESH_CANDIDATES = 64   // frames considered per class

  // A physical frame (page) and the virtual spans aliasing it.  bits and
  // live change atomically (the owner CPU sets bits of an attached frame
  // without a lock; frees clear them under the class lock).
  layout.struct @mesh_frame expect_size 144 {
    layout.field @link : @ilist_node    // class list of detached frames with free slots
    layout.field @all : @ilist_node     // every frame
    layout.field @pa : i64
    layout.field @cls : i64
    layout.field @live : i64
    layout.field @nalias : i64
    layout.field @alias : i64 count 4   // span (virtual page) indices
    layout.field @bits : i64 count 4    // occupied slots (<= 256)
    layout.field @owner : i64           // attached to CPU owner - 1; 0 detached
    layout.field @state : i64           // MESH_IDLE, _MESHING, _MOVING, _DEAD
  }
  layout.const @MESH_IDLE = 0
  layout.const @MESH_MESHING = 1       // a meshing pair (off the class list)
  layout.const @MESH_MOVING = 2        // being relocated (mesh_prepare)
  layout.const @MESH_DEAD = 3          // being released

  // Per class: its lock (frames' lists, aliases and the free path), the
  // detached frames with free slots, frame count.
  layout.struct @mesh_class align 64 expect_size 64 {
    layout.field @lock : i64
    layout.field @partial : @ilist_node
    layout.field @size : i64
    layout.field @frames : i64
    layout.field @pad : i64 count 3
  }

  // A CPU's attached frame of one class and its shuffle vector (Mesh,
  // PLDI 2019, sec. 4.1): the frame's free slots at attach time in random
  // order; allocation pops the vector.
  layout.struct @mesh_attach expect_size 280 {
    layout.field @frame : !llvm.ptr
    layout.field @left : i64            // slots left in vec
    layout.field @rng : i64             // xorshift64 state
    layout.field @vec : i8 count 256
  }
  // Frames from which mesh_compact searches the classes in parallel.
  layout.const @MESH_PAR_FRAMES = 1024
}
