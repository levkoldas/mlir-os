// Resident name index (guest/store/names.mlir) and the per-volume RAM
// state behind @store::@resid (the name index and the tracing collection,
// guest/store/gc.mlir).
module {
  // A mirrored directory stays a sorted vector of at most @NDIR_VEC entries
  // until an insert would exceed it, then becomes an ART.
  layout.const @NDIR_VEC = 16
  // Resident name entries per volume, split evenly between the shards'
  // mirrors (whole directories are evicted).
  layout.const @NAMES_MAX = 65536
  // Name-tree entries a directory load copies per shard-lock hold.
  layout.const @NAMES_LOAD_BATCH = 256
  // @ndir::@state
  layout.const @NDIR_COMPLETE = 0
  layout.const @NDIR_LOADING = 1
  layout.const @NDIR_DEAD = 2               // dropped while loading: the loader frees it

  // One mirrored directory (the lock of the directory's shard).
  layout.struct @ndir expect_size 184 {
    layout.field @node : @ilist_node        // first: SIEVE queue of @nmirror
    layout.field @dir : i64
    layout.field @n : i64                   // entries
    layout.field @ref : i64                 // SIEVE reference (visited) bit
    layout.field @state : i64               // @NDIR_*
    layout.field @art : !llvm.ptr           // lib/container/art.mlir, null while small
    layout.field @vec : !llvm.ptr count @NDIR_VEC   // sorted @nent pointers while small
  }
  // Small-vector entry, allocated with its name bytes after the record.
  layout.struct @nent expect_size 16 {
    layout.field @oid : i64
    layout.field @len : i64
  }
  // One shard's name mirror: the directories of that shard (its lock;
  // counters read without it).  The tail pads it to two cache lines so the
  // hot words of neighbouring shards' mirrors never share a line.
  layout.struct @nmirror expect_size 128 {
    layout.field @dirs : !llvm.ptr          // hashmap directory id -> @ndir
    layout.field @ring : @ilist_node
    layout.field @entries : i64             // resident entries, <= @NAMES_MAX
    layout.field @hits : i64                // lookups answered from RAM
    layout.field @misses : i64              // lookups that read the name tree
    layout.field @promotions : i64          // small vectors promoted to ARTs
    layout.field @ndirs : i64
    layout.field @cap : i64                 // resident entries allowed: @NAMES_MAX / shards
    layout.field @hand : !llvm.ptr          // SIEVE hand: next directory examined (null: the oldest)
    layout.field @pad : i64 count 6
  }
  // Directory load context (cb_load; the mount preload, cb_preload, uses
  // @m, @rec and @err).
  layout.struct @nload_cx expect_size 304 {
    layout.field @m : !llvm.ptr             // @nmirror
    layout.field @rec : !llvm.ptr
    layout.field @n : i64                   // entries this batch
    layout.field @err : i64
    layout.field @skip : i64                // step over the key equal to @last
    layout.field @llen : i64
    layout.field @last : i8 count 256       // last key copied (tree form)
  }
  // Mirror batch context (cb_copy).
  layout.struct @nbatch_cx expect_size 40 {
    layout.field @ents : !llvm.ptr          // @view_ent array
    layout.field @n : i64
    layout.field @max : i64
    layout.field @skip : !llvm.ptr          // name to step over, or null
    layout.field @slen : i64
  }

  layout.struct @resid expect_size 1176 {
    layout.field @names : @nmirror count @STORE_MAX_SHARDS   // by shard
    layout.field @rotor : i64               // shard of the next new directory (store/view.mlir view_mkdir)
    layout.field @gc : @gcstate
  }
}
