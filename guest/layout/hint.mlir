// Application cache hints and the store's joint controller
// (guest/store/hint.mlir, guest/store/ctl.mlir, spec §15.6).
module {
  // obj_hint kinds.
  layout.const @HINT_STREAM = 0         // 1: reads do not fill the chunk cache
  layout.const @HINT_PRIO = 1           // reuse priority 0..3
  layout.const @HINT_PIN = 2            // keep read chunks resident this many ms
  layout.const @HINT_PREFETCH = 3       // chunks to load ahead of a read
  layout.const @HINT_PRIO_MAX = 3
  layout.const @HINT_PIN_MAX = 16777215
  layout.const @HINT_PREFETCH_MAX = 16
  // Prefetch distance of media playback sources (media/player.mlir).
  layout.const @MSRC_PREFETCH = 4

  // Packed hint word: an object's hints (@hint_tab, and without the busy
  // bit in the reader snapshot @store::@hints_rd) and the read path's argument (st_hint_word, obj_read_view,
  // extent_load_ref, cache_put_ref): bit 0 no cache fill, bits 1-2 reuse
  // priority, bits 8-31 pin (ms), bits 32-39 prefetch distance (chunks).
  layout.const @HINTW_NOCACHE = 1
  layout.const @HINTW_PRIO_SHIFT = 1
  layout.const @HINTW_PRIO_MASK = 3
  layout.const @HINTW_PIN_SHIFT = 8
  layout.const @HINTW_PIN_MASK = 16777215
  layout.const @HINTW_PF_SHIFT = 32
  layout.const @HINTW_PF_MASK = 255

  // A prefetch of the object is running (st_prefetch; kept in the table).
  layout.const @HINTW_BUSY = 1099511627776

  // Authoritative hint table (@store::@hints, under @store::@hints_lock):
  // map object id -> slot + 1 over a dense slot array of {id, word}.
  layout.struct @hint_tab expect_size 40 {
    layout.field @map : !llvm.ptr       // lib/container/hashmap.mlir
    layout.field @vec : !llvm.ptr       // slots, 16 bytes each
    layout.field @n : i64               // slots in use
    layout.field @cap : i64             // slots allocated
    layout.field @pad : i64
  }

  // Prefetch job (st_prefetch -> pf_task).
  layout.struct @pf_job expect_size 40 {
    layout.field @st : !llvm.ptr
    layout.field @oid : i64
    layout.field @first : i64           // first chunk
    layout.field @n : i64               // chunks
    layout.field @pad : i64
  }

  // Joint controller state (@store::@ctl, store/ctl.mlir): counter
  // snapshots of the last step and the knobs it set.
  layout.struct @store_ctl expect_size 176 {
    layout.field @t_last : i64          // time of the last step (monotonic ns), 0 none
    layout.field @hits : i64            // cache_stat 0
    layout.field @misses : i64          // cache_stat 1
    layout.field @ghits : i64           // cache_stat 11
    layout.field @loads : i64           // extent_stat 0
    layout.field @dev_ns : i64          // extent_stat 2
    layout.field @qdelay : i64          // run-queue delay summed over CPUs
    layout.field @cmds : i64            // blk_stat 1 of the store device
    layout.field @ra_hits : i64         // blk_stat 3
    layout.field @ra_pf : i64           // blk_stat 4
    layout.field @floor : i64           // cache capacity at the first step (chunks)
    layout.field @target : i64          // cache capacity set (chunks)
    layout.field @width : i64           // compression parallelism
    layout.field @ra_max : i64          // read-ahead window limit (sectors)
    layout.field @depth : i64           // device queue depth limit
    layout.field @steps : i64
    layout.field @lat : i64             // last miss latency (ns per device load)
    layout.field @gain : i64            // last ghost gain (ns per step)
    layout.field @cpu : i64             // last CPU pressure (permille)
    layout.field @streak : i64          // consecutive steps voting the same way (signed)
    layout.field @pad : i64 count 2
  }
  // Monotonic time between controller steps (1 s).
  layout.const @CTL_PERIOD_NS = 1000000000
}
