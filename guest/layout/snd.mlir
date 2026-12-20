// virtio-sound wire records (§5.14, little endian) and driver objects
// (virtio/snd.mlir).
module {
  layout.const @SND_EVENTS = 8
  // Deepest playback queue snd_play_open accepts, in 20 ms periods: three
  // descriptors a period fit QEMU's 64-entry tx queue without indirect
  // descriptors.
  layout.const @SND_PLAY_MAX_PERIODS = 16

  // Request header {le32 code} / response header {le32 status}.
  layout.struct @snd_hdr expect_size 4 {
    layout.field @code : i32
  }

  // Item information request (§5.14.6.2).
  layout.struct @snd_query_info expect_size 16 {
    layout.field @code : i32
    layout.field @start_id : i32
    layout.field @count : i32
    layout.field @size : i32
  }

  // PCM request header {code, stream_id}: PREPARE, RELEASE, START, STOP.
  layout.struct @snd_pcm_hdr expect_size 8 {
    layout.field @code : i32
    layout.field @stream_id : i32
  }

  layout.struct @snd_pcm_set_params expect_size 24 {
    layout.field @code : i32
    layout.field @stream_id : i32
    layout.field @buffer_bytes : i32
    layout.field @period_bytes : i32
    layout.field @features : i32
    layout.field @channels : i8
    layout.field @format : i8
    layout.field @rate : i8
    layout.field @padding : i8
  }

  // Information items; in a response they follow the 4-byte status, so
  // their 8-byte fields are unaligned there.
  layout.struct @snd_pcm_info expect_size 32 {
    layout.field @hda_fn_nid : i32
    layout.field @features : i32
    layout.field @formats : i64
    layout.field @rates : i64
    layout.field @direction : i8
    layout.field @channels_min : i8
    layout.field @channels_max : i8
    layout.field @padding : i8 count 5
  }

  layout.struct @snd_jack_info expect_size 24 {
    layout.field @hda_fn_nid : i32
    layout.field @features : i32
    layout.field @hda_reg_defconf : i32
    layout.field @hda_reg_caps : i32
    layout.field @connected : i8
    layout.field @padding : i8 count 7
  }

  layout.struct @snd_chmap_info expect_size 24 {
    layout.field @hda_fn_nid : i32
    layout.field @direction : i8
    layout.field @channels : i8
    layout.field @positions : i8 count 18
  }

  layout.struct @snd_event expect_size 8 {
    layout.field @type : i32
    layout.field @data : i32
  }

  // The event queue's buffers.
  layout.struct @snd_events expect_size 64 {
    layout.field @ev : @snd_event count @SND_EVENTS
  }

  // I/O message header and trailing status (§5.14.6.8).
  layout.struct @snd_pcm_xfer expect_size 4 {
    layout.field @stream_id : i32
  }

  layout.struct @snd_pcm_status expect_size 8 {
    layout.field @status : i32
    layout.field @latency_bytes : i32
  }

  // Device configuration space (§5.14.4); controls only with
  // VIRTIO_SND_F_CTLS (virtio 1.3).
  layout.struct @snd_cfg expect_size 16 {
    layout.field @jacks : i32
    layout.field @streams : i32
    layout.field @chmaps : i32
    layout.field @controls : i32
  }

  // Control elements (virtio 1.3 §5.14.6.10, Linux
  // include/uapi/linux/virtio_snd.h).  CTL_INFO item: the value union
  // (integer {le32 min, max, step}, integer64 {le64 min, max, step},
  // enumerated {le32 items}) sits at its 8-byte alignment.
  layout.const @SND_CTL_NAME = 44
  layout.const @SND_CTL_VALUE = 512
  layout.struct @snd_ctl_info expect_size 96 {
    layout.field @hda_fn_nid : i32
    layout.field @role : i32            // UNDEFINED 0, VOLUME 1, MUTE 2, GAIN 3
    layout.field @type : i32            // BOOLEAN 0, INTEGER 1, INTEGER64 2, ENUMERATED 3, BYTES 4, IEC958 5
    layout.field @access : i32          // 1 << READ 0, WRITE 1, VOLATILE 2, INACTIVE 3, TLV_READ 4, TLV_WRITE 5, TLV_COMMAND 6
    layout.field @count : i32           // members of the value
    layout.field @index : i32
    layout.field @name : i8 count @SND_CTL_NAME
    layout.field @pad : i32
    layout.field @value : i64 count 3
  }
  layout.struct @snd_ctl_int expect_size 12 {
    layout.field @min : i32
    layout.field @max : i32
    layout.field @step : i32
  }
  layout.struct @snd_ctl_int64 expect_size 24 {
    layout.field @min : i64
    layout.field @max : i64
    layout.field @step : i64
  }

  // {hdr code, le32 control_id}: CTL_ENUM_ITEMS, CTL_READ, CTL_TLV_READ,
  // and the head of CTL_WRITE (+ 512-byte value), CTL_TLV_WRITE and
  // CTL_TLV_COMMAND (+ TLV data).
  layout.struct @snd_ctl_hdr expect_size 8 {
    layout.field @code : i32
    layout.field @control_id : i32
  }

  // EVT_CTL_NOTIFY: {hdr type, le16 control_id, le16 mask (1 << VALUE 0,
  // INFO 1, TLV 2)}.
  layout.struct @snd_ctl_event expect_size 8 {
    layout.field @type : i32
    layout.field @control_id : i16
    layout.field @mask : i16
  }

  // Period slot: one queued I/O message and its waiter.
  layout.struct @snd_slot expect_size 112 {
    layout.field @waiter : @vq_waiter   // result: used length or errno; INT64_MIN while queued
    layout.field @data : !llvm.ptr      // period bytes + @snd_pcm_status
    layout.field @xfer : @snd_pcm_xfer
    layout.field @pad : i32
  }

  // PCM stream object.
  layout.struct @snd_stream expect_size 160 {
    layout.field @sid : i64             // stream id
    layout.field @dir : i64             // 0 output, 1 input
    layout.field @frame_bytes : i64
    layout.field @period : i64          // period bytes
    layout.field @periods : i64
    layout.field @head : i64            // oldest unconsumed period
    layout.field @tail : i64            // periods submitted
    layout.field @off : i64             // byte offset in the current period
    layout.field @slots : !llvm.ptr     // @snd_slot[periods]
    layout.field @q : !llvm.ptr
    layout.field @started : i64
    layout.field @failed : i64
    layout.field @held : i64            // bytes held in the head period (capture)
    layout.field @collected : i64       // head period collected (capture)
    layout.field @fmt : i64             // VIRTIO_SND_PCM_FMT_*
    layout.field @gain : @au_gain       // master gain ramp (playback,
                                        // media/volume.mlir)
  }
}
