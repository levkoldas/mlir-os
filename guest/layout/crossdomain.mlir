// render/crossdomain.mlir: the cross-domain context protocol of
// virtio-gpu context type CROSS_DOMAIN (capset 5; rutabaga_gfx
// src/cross_domain/cross_domain_protocol.rs, v0.1.85: little-endian
// records, every command starting with @xd_hdr whose cmd_size is the
// record's size) and the client object.
module {
  layout.const @XD_CAPSET = 5
  layout.const @XD_CMD_INIT = 1
  layout.const @XD_CMD_GET_IMAGE_REQUIREMENTS = 2
  layout.const @XD_CMD_POLL = 3
  layout.const @XD_CMD_SEND = 4
  layout.const @XD_CMD_RECEIVE = 5
  layout.const @XD_CHANNEL_WAYLAND = 1
  layout.const @XD_ID_VIRTGPU_BLOB = 1
  layout.const @XD_QUERY_RING = 0
  layout.const @XD_CHANNEL_RING = 1
  layout.const @XD_MAX_IDENTIFIERS = 28
  // One ring page each: the host writes a RECEIVE record and at most
  // 4096 - sizeof(@xd_send_receive) payload bytes (its receive buffer).
  layout.const @XD_RING_BYTES = 4096

  layout.struct @xd_hdr expect_size 8 {
    layout.field @cmd : i8
    layout.field @ring_idx : i8
    layout.field @cmd_size : i16
    layout.field @pad : i32
  }

  // GET_CAPSET(5) data.
  layout.struct @xd_caps expect_size 16 {
    layout.field @version : i32
    layout.field @supported_channels : i32   // bit n: channel type n
    layout.field @supports_dmabuf : i32
    layout.field @supports_external_gpu_memory : i32
  }

  layout.struct @xd_init expect_size 36 {
    layout.field @hdr : @xd_hdr
    layout.field @query_ring_id : i32
    layout.field @channel_ring_id : i32
    layout.field @channel_type : i32
    layout.field @socket_uuid : i8 count 16
  }

  layout.struct @xd_get_image_reqs expect_size 24 {
    layout.field @hdr : @xd_hdr
    layout.field @width : i32
    layout.field @height : i32
    layout.field @drm_format : i32
    layout.field @flags : i32
  }

  // The query ring's answer to GET_IMAGE_REQUIREMENTS; blob_id names the
  // allocation for RESOURCE_CREATE_BLOB (HOST3D) in the context.
  layout.struct @xd_image_reqs expect_size 64 {
    layout.field @strides : i32 count 4
    layout.field @offsets : i32 count 4
    layout.field @modifier : i64
    layout.field @size : i64
    layout.field @blob_id : i32
    layout.field @map_info : i32
    layout.field @memory_idx : i32
    layout.field @physical_device_idx : i32
  }

  // SEND (guest to host) and RECEIVE (host to guest, in the channel
  // ring); opaque_data_size payload bytes follow.
  layout.struct @xd_send_receive expect_size 352 {
    layout.field @hdr : @xd_hdr
    layout.field @num_identifiers : i32
    layout.field @opaque_data_size : i32
    layout.field @identifiers : i32 count @XD_MAX_IDENTIFIERS
    layout.field @identifier_types : i32 count @XD_MAX_IDENTIFIERS
    layout.field @identifier_sizes : i32 count @XD_MAX_IDENTIFIERS
  }

  // The client: its context, the two guest-memory ring blobs (resource
  // ids and pages), the poll command, the poll's state (XD_POLL_*) and
  // result under @lock, the wait object the poll's completion signals,
  // and the closing flag.
  layout.const @XD_POLL_IDLE = 0
  layout.const @XD_POLL_ARMED = 1
  layout.const @XD_POLL_DONE = 2
  layout.struct @xd expect_size 128 {
    layout.field @ctx : i64
    layout.field @qring_id : i64
    layout.field @cring_id : i64
    layout.field @qring : !llvm.ptr
    layout.field @cring : !llvm.ptr
    layout.field @poll_cmd : @xd_hdr
    layout.field @lock : i64
    layout.field @poll : i64
    layout.field @poll_err : i64
    layout.field @closing : i64
    layout.field @caps : @xd_caps
    layout.field @wait : i64 count 4
  }
}
