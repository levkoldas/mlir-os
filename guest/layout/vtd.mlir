// VT-d remapping unit and domain records (io/vtd_unit.mlir, io/vtd_pt.mlir).
module {
  // State bits of a requester-id table word (io/vtd_pt.mlir @rid_dir): the
  // word holds a domain pointer (16-byte aligned) or-ed with one of them
  // while an attach or a detach of that requester id is in progress.
  layout.const @RID_ATTACHING = 1
  layout.const @RID_DETACHING = 2
  // One DRHD unit.
  layout.struct @vtd_unit expect_size 400 {
    layout.field @base : i64            // register base
    layout.field @cap : i64
    layout.field @ecap : i64
    layout.field @segment : i64
    layout.field @flags : i64           // DRHD flags
    layout.field @gcmd : i64            // GCMD shadow (TE, QIE, IRE, CFI)
    layout.field @root : i64            // root table
    layout.field @iq : i64              // invalidation queue
    layout.field @iq_tail : i64         // IQT in bytes (iq_lock)
    layout.field @iq_lock : i32
    layout.field @pad0 : i32
    layout.field @iq_status : !llvm.ptr // u32 status per queue slot (io/vtd_inv.mlir)
    layout.field @mode : i64            // 0 off, 1 legacy, 2 scalable
    layout.field @levels : i64
    layout.field @ndid : i64            // domain ids
    layout.field @fro : i64             // fault record offset
    layout.field @nfr : i64             // fault records
    layout.field @iotlb_off : i64       // IOTLB register offset
    layout.field @width : i64           // IOVA width
    layout.field @qi_on : i64
    layout.field @ir_on : i64
    layout.field @dsz : i64             // descriptor bytes
    layout.field @index : i64
    layout.field @rids : i64            // requester ids attached
    layout.field @span : i64            // register span
    layout.field @ver : i64
    layout.field @reg_lock : i32        // register-based invalidation, write-buffer flush
    layout.field @ctx_lock : i32        // domain-id bitmap, context-entry writes (io/vtd_pt.mlir)
    layout.field @walks : i64           // page-table walks by vtd_map / vtd_unmap
    layout.field @leaf_lines : i64      // 64-byte lines of leaf entries written back in batches
    layout.field @iq_free : i64         // free queue slots (iq_lock)
    layout.field @iq_fhead : i64        // oldest slot not retired (iq_lock)
    layout.field @dflush : i64          // domain-wide IOTLB flushes issued
    layout.field @dflush_joined : i64   // domain flushes served by another caller's
    layout.field @did_map : i64 count 16  // domain-id bitmap (1024 bits)
    layout.field @up_ns : i64           // bring-up time (vtd_init's child task)
    layout.field @init_ns : i64         // vtd_init wall time, all units
  }

  // One DMA remapping domain.
  layout.struct @vtd_domain expect_size 104 {
    layout.field @unit : !llvm.ptr      // @vtd_unit
    layout.field @did : i64
    layout.field @root : i64            // page-table root
    layout.field @levels : i64
    layout.field @first_stage : i64     // 0/1
    layout.field @superpages : i64      // bit 0 2 MiB, bit 1 1 GiB
    layout.field @pasid_dir : i64
    layout.field @pasid_table : i64
    layout.field @rids : i64            // requester ids attached
    layout.field @width : i64           // IOVA width
    layout.field @fl_start : i64        // domain flush generations started
    layout.field @fl_done : i64         //   and completed (io/vtd_inv.mlir)
    layout.field @fl_busy : i64         // a domain flush is being issued
  }
}
