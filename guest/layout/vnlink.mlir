// One Venus context's link to the host (render/vnlink.mlir), embedded in
// the renderer's @vkr and the compute context's @vkc.
module {
  // The stream is sent in submissions of about this many bytes at most
  // (vnl_spill): the host's render server receives a submission as one
  // SEQPACKET message, which its socket buffer bounds (212992 bytes,
  // net.core.wmem_default, on the measurement host).
  layout.const @VN_SPILL = 65536
  layout.struct @vn_link {
    layout.field @ctx : i64              // virtio-gpu context id (VENUS capset)
    layout.field @enc : !llvm.ptr        // the stream of the next submission
    layout.field @reply_res : i64
    layout.field @reply : !llvm.ptr      // mapped reply stream
    layout.field @reply_hoff : i64
    layout.field @next_id : i64          // next guest-chosen object id
    layout.field @device : i64           // the VkDevice (0 before)
    layout.field @memflags : i64 count @VKR_MEMTYPES  // the physical device's memory type flags
    layout.field @nmem : i64
    layout.field @spill_err : i64        // first failed vnl_spill (0: none)
  }
}
