// virtio-fs records (virtio/fs.mlir): virtio 1.2 §5.11 configuration,
// FUSE protocol 7.38 structures (linux/fuse.h, little-endian), the FUSE
// notify messages and DAX mapping requests, and the driver's attribute
// cache, node table (dentry cache), DAX window and output records.
module {
  layout.const @FS_CACHE_SLOTS = 16     // attribute cache, a power of two
  layout.const @FS_NODE_SLOTS = 32      // node table entries
  layout.const @FS_NAME_MAX = 48        // longest cached dentry name + 1
  layout.const @FS_DAX_SLOTS = 64       // DAX window slots tracked
  layout.const @FS_DAX_SHIFT = 21       // 2 MiB DAX chunks (Linux FUSE_DAX_SHIFT)
  layout.const @FS_DAX_HINTS = 128      // slot hint table (2 x slots, power of 2)
  layout.const @FS_NOTIFY_BUFS = 8      // notification queue buffers
  layout.const @VIRTIO_FS_F_NOTIFICATION = 1   // feature bit 0
  layout.const @VIRTIO_FS_SHMCAP_ID_CACHE = 0
  layout.const @FUSE_MAP_ALIGNMENT = 67108864  // init flag bit 26
  layout.const @FUSE_SETUPMAPPING_FLAG_WRITE = 1
  layout.const @FUSE_SETUPMAPPING_FLAG_READ = 2
  layout.const @FUSE_NOTIFY_INVAL_INODE = 2
  layout.const @FUSE_NOTIFY_INVAL_ENTRY = 3
  layout.const @FUSE_NOTIFY_DELETE = 6

  layout.struct @virtio_fs_config expect_size 44 {
    layout.field @tag : i8 count 36     // not NUL-terminated when full
    layout.field @num_request_queues : i32
    layout.field @notify_buf_size : i32 // VIRTIO_FS_F_NOTIFICATION
  }

  layout.struct @fuse_in_header expect_size 40 {
    layout.field @len : i32
    layout.field @opcode : i32
    layout.field @unique : i64
    layout.field @nodeid : i64
    layout.field @uid : i32
    layout.field @gid : i32
    layout.field @pid : i32
    layout.field @total_extlen : i16
    layout.field @padding : i16
  }

  layout.struct @fuse_out_header expect_size 16 {
    layout.field @len : i32
    layout.field @error : i32           // -errno
    layout.field @unique : i64
  }

  layout.struct @fuse_attr expect_size 88 {
    layout.field @ino : i64
    layout.field @size : i64
    layout.field @blocks : i64
    layout.field @atime : i64
    layout.field @mtime : i64
    layout.field @ctime : i64
    layout.field @atimensec : i32
    layout.field @mtimensec : i32
    layout.field @ctimensec : i32
    layout.field @mode : i32
    layout.field @nlink : i32
    layout.field @uid : i32
    layout.field @gid : i32
    layout.field @rdev : i32
    layout.field @blksize : i32
    layout.field @flags : i32
  }

  layout.struct @fuse_entry_out expect_size 128 {
    layout.field @nodeid : i64
    layout.field @generation : i64
    layout.field @entry_valid : i64
    layout.field @attr_valid : i64
    layout.field @entry_valid_nsec : i32
    layout.field @attr_valid_nsec : i32
    layout.field @attr : @fuse_attr
  }

  // FORGET request: header and fuse_forget_in.
  layout.struct @fuse_forget_msg expect_size 48 {
    layout.field @hdr : @fuse_in_header
    layout.field @nlookup : i64
  }

  layout.struct @fuse_getattr_in expect_size 16 {
    layout.field @getattr_flags : i32
    layout.field @dummy : i32
    layout.field @fh : i64
  }

  layout.struct @fuse_attr_out expect_size 104 {
    layout.field @attr_valid : i64
    layout.field @attr_valid_nsec : i32
    layout.field @dummy : i32
    layout.field @attr : @fuse_attr
  }

  layout.struct @fuse_open_in expect_size 8 {
    layout.field @flags : i32
    layout.field @open_flags : i32
  }

  layout.struct @fuse_open_out expect_size 16 {
    layout.field @fh : i64
    layout.field @open_flags : i32
    layout.field @backing_id : i32
  }

  layout.struct @fuse_release_in expect_size 24 {
    layout.field @fh : i64
    layout.field @flags : i32
    layout.field @release_flags : i32
    layout.field @lock_owner : i64
  }

  // fuse_read_in and fuse_write_in (same layout).
  layout.struct @fuse_rw_in expect_size 40 {
    layout.field @fh : i64
    layout.field @offset : i64
    layout.field @size : i32
    layout.field @rw_flags : i32
    layout.field @lock_owner : i64
    layout.field @flags : i32
    layout.field @padding : i32
  }

  layout.struct @fuse_write_out expect_size 8 {
    layout.field @size : i32
    layout.field @padding : i32
  }

  // Directory entry head; namelen name bytes follow, padded to 8.
  layout.struct @fuse_dirent expect_size 24 {
    layout.field @ino : i64
    layout.field @off : i64
    layout.field @namelen : i32
    layout.field @type : i32
  }

  layout.struct @fuse_init_in expect_size 64 {
    layout.field @major : i32
    layout.field @minor : i32
    layout.field @max_readahead : i32
    layout.field @flags : i32
    layout.field @flags2 : i32
    layout.field @unused : i32 count 11
  }

  layout.struct @fuse_init_out expect_size 64 {
    layout.field @major : i32
    layout.field @minor : i32
    layout.field @max_readahead : i32
    layout.field @flags : i32
    layout.field @max_background : i16
    layout.field @congestion_threshold : i16
    layout.field @max_write : i32
    layout.field @time_gran : i32
    layout.field @max_pages : i16
    layout.field @map_alignment : i16
    layout.field @flags2 : i32
    layout.field @max_stack_depth : i32
    layout.field @unused : i32 count 6
  }

  layout.struct @fuse_setupmapping_in expect_size 40 {
    layout.field @fh : i64
    layout.field @foffset : i64
    layout.field @len : i64
    layout.field @flags : i64           // FUSE_SETUPMAPPING_FLAG_*
    layout.field @moffset : i64         // offset in the DAX window
  }

  // FUSE_REMOVEMAPPING: le32 count, then count of these.
  layout.struct @fuse_removemapping_one expect_size 16 {
    layout.field @moffset : i64
    layout.field @len : i64
  }

  // Notification queue buffers: @fuse_out_header (unique 0, error = the
  // notify code), then one of these; names follow with a NUL.
  layout.struct @fuse_notify_inval_inode_out expect_size 24 {
    layout.field @ino : i64
    layout.field @off : i64
    layout.field @len : i64
  }
  layout.struct @fuse_notify_inval_entry_out expect_size 16 {
    layout.field @parent : i64
    layout.field @namelen : i32
    layout.field @flags : i32
  }
  layout.struct @fuse_notify_delete_out expect_size 24 {
    layout.field @parent : i64
    layout.field @child : i64
    layout.field @namelen : i32
    layout.field @padding : i32
  }

  // Node table entry (nodeid 0: free): the server lookups this driver
  // holds for the node, the callers' references, and the dentry naming it
  // (valid until dexpires; 0 after an invalidation).
  layout.struct @fs_node expect_size 96 {
    layout.field @nodeid : i64
    layout.field @parent : i64
    layout.field @nlookup : i64
    layout.field @users : i64
    layout.field @dexpires : i64        // monotonic ns
    layout.field @namelen : i64
    layout.field @name : i8 count @FS_NAME_MAX
  }

  // Node table (global @fs_nodes).
  layout.struct @fs_node_table expect_size 3088 {
    layout.field @lock : i64            // spin lock, interrupts saved
    layout.field @seq : i32             // seqlock over the entries' identities and dentries
    layout.field @pad : i32
    layout.field @slots : @fs_node count @FS_NODE_SLOTS
  }

  // DAX window slot i maps len bytes (whole pages) of a 2 MiB file chunk
  // at window offset i << FS_DAX_SHIFT (node 0: free).  The identity
  // (node, chunk) and len / writable change only under the window lock
  // while the slot is claimed (state 2: one pin, not ready); state changes
  // by atomic read-modify-write.
  layout.struct @fs_dax_slot expect_size 56 {
    layout.field @node : i64
    layout.field @chunk : i64           // file offset >> FS_DAX_SHIFT
    layout.field @len : i64             // bytes mapped from the chunk start
    layout.field @writable : i64
    layout.field @state : i64           // pins << 1 | ready (copies in
                                        // progress, SETUPMAPPING done)
    layout.field @stamp : i64           // last use (TSC; LRU)
    layout.field @pad : i64
  }

  // DAX window (global @fs_dax).  hint: (node, chunk) hash -> slot + 1
  // (0: none), written under the lock, read without it (a hit is
  // confirmed on the pinned slot).
  layout.struct @fs_dax_state expect_size 3744 {
    layout.field @lock : i64            // spin lock
    layout.field @base : !llvm.ptr      // window, mapped write-back
    layout.field @nslots : i64          // 0: no DAX
    layout.field @pad : i64
    layout.field @slots : @fs_dax_slot count @FS_DAX_SLOTS
    layout.field @hint : i8 count @FS_DAX_HINTS
  }

  // Attribute cache entry (nodeid 0: free).
  layout.struct @fs_cache_slot expect_size 32 {
    layout.field @nodeid : i64
    layout.field @size : i64
    layout.field @mode : i64
    layout.field @expires : i64         // monotonic ns
  }

  // Attribute cache (global @fs_cache).
  layout.struct @fs_attr_cache expect_size 536 {
    layout.field @lock : i64            // spin lock (writers)
    layout.field @next : i64            // round-robin replacement slot
    layout.field @seq : i32             // seqlock: readers take no lock
    layout.field @pad : i32
    layout.field @slots : @fs_cache_slot count @FS_CACHE_SLOTS
  }

  // fs_getattr output.
  layout.struct @fs_attr_result expect_size 16 {
    layout.field @size : i64
    layout.field @mode : i64
  }

  // fs_dirent output.
  layout.struct @fs_dirent_out expect_size 40 {
    layout.field @ino : i64
    layout.field @off : i64
    layout.field @type : i64
    layout.field @namelen : i64
    layout.field @name : !llvm.ptr
  }
}
