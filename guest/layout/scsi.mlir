// virtio-scsi records (virtio/scsi.mlir): virtio 1.2 §5.6 request and
// event structures (little-endian) and SCSI CDBs / parameter data
// (big-endian multi-byte values, written and read with parse/be.mlir).
module {
  layout.const @SCSI_CDB_SIZE = 32      // cdb_size (virtio default)

  // struct virtio_scsi_config (§5.6.4), device configuration space.
  layout.struct @virtio_scsi_config expect_size 36 {
    layout.field @num_queues : i32      // request queues (>= 1)
    layout.field @seg_max : i32
    layout.field @max_sectors : i32
    layout.field @cmd_per_lun : i32
    layout.field @event_info_size : i32
    layout.field @sense_size : i32
    layout.field @cdb_size : i32
    layout.field @max_channel : i16
    layout.field @max_target : i16
    layout.field @max_lun : i32
  }

  // Single-level LUN, flat space addressing (§5.6.6.1).
  layout.struct @scsi_lun expect_size 8 {
    layout.field @method : i8           // 1
    layout.field @target : i8
    layout.field @lun_hi : i8           // 0x40 | lun >> 8
    layout.field @lun_lo : i8
    layout.field @reserved : i8 count 4
  }

  // struct virtio_scsi_cmd_req: the device reads the first
  // offset(@cdb) + SCSI_CDB_SIZE (51) bytes; the rest is padding.
  layout.struct @scsi_cmd_req expect_size 56 {
    layout.field @lun : @scsi_lun
    layout.field @id : i64              // tag
    layout.field @task_attr : i8
    layout.field @prio : i8
    layout.field @crn : i8
    layout.field @cdb : i8 count @SCSI_CDB_SIZE
  }

  // struct virtio_scsi_cmd_resp.
  layout.struct @scsi_cmd_resp expect_size 108 {
    layout.field @sense_len : i32
    layout.field @resid : i32
    layout.field @status_qualifier : i16
    layout.field @status : i8           // SCSI status, GOOD 0
    layout.field @response : i8         // VIRTIO_SCSI_S_OK 0
    layout.field @sense : i8 count 96   // @scsi_sense
  }

  // Fixed-format sense data (SPC-5 4.4.3).
  layout.struct @scsi_sense expect_size 18 {
    layout.field @response_code : i8
    layout.field @obsolete : i8
    layout.field @key : i8              // sense key in bits 3:0
    layout.field @information : i8 count 4
    layout.field @additional_len : i8
    layout.field @cmd_info : i8 count 4
    layout.field @asc : i8
    layout.field @ascq : i8
    layout.field @fruc : i8
    layout.field @sks : i8 count 3
  }

  // Descriptor-format sense data header (SPC-5 4.4.2); descriptors follow.
  layout.struct @scsi_sense_desc expect_size 8 {
    layout.field @response_code : i8    // 72h current, 73h deferred
    layout.field @key : i8              // sense key in bits 3:0
    layout.field @asc : i8
    layout.field @ascq : i8
    layout.field @reserved : i8 count 3
    layout.field @additional_len : i8
  }

  // scsi_sense_parse output: either sense format reduced to what the
  // driver's policy (scsi_sense_action) and callers use.
  layout.struct @scsi_sense_info expect_size 32 {
    layout.field @key : i64
    layout.field @asc : i64
    layout.field @ascq : i64
    layout.field @flags : i64           // bit 0 deferred, bit 1 descriptor
  }

  // struct virtio_scsi_event.
  layout.struct @scsi_event expect_size 16 {
    layout.field @event : i32
    layout.field @lun : @scsi_lun
    layout.field @reason : i32
  }

  // struct virtio_scsi_ctrl_tmf_req (device-readable part).
  layout.struct @scsi_tmf_req expect_size 24 {
    layout.field @type : i32            // VIRTIO_SCSI_T_TMF 0
    layout.field @subtype : i32
    layout.field @lun : @scsi_lun
    layout.field @id : i64
  }

  // struct virtio_scsi_ctrl_an_req (§5.6.6.2.2), device-readable.
  layout.struct @scsi_an_req expect_size 16 {
    layout.field @type : i32            // AN_QUERY 1, AN_SUBSCRIBE 2
    layout.field @lun : @scsi_lun
    layout.field @event_requested : i32
  }

  // struct virtio_scsi_ctrl_an_resp: the device writes 5 bytes.
  layout.struct @scsi_an_resp expect_size 8 {
    layout.field @event_actual : i32
    layout.field @response : i8
    layout.field @pad : i8 count 3
  }

  // 16-byte CDB (READ/WRITE (16), SERVICE ACTION IN (16)); 10-byte and
  // 6-byte CDBs use @op only.
  layout.struct @scsi_cdb16 expect_size 16 {
    layout.field @op : i8
    layout.field @action : i8           // flags / service action
    layout.field @lba : i8 count 8      // be64
    layout.field @len : i8 count 4      // be32 transfer / allocation length
    layout.field @group : i8
    layout.field @control : i8
  }

  // READ CAPACITY (10) parameter data (SBC-4 5.19.2), big-endian.
  layout.struct @scsi_cap10 expect_size 8 {
    layout.field @last_lba : i32
    layout.field @block_len : i32
  }

  // READ CAPACITY (16) parameter data (SBC-4 5.20.2), big-endian.
  layout.struct @scsi_cap16 expect_size 32 {
    layout.field @last_lba : i64
    layout.field @block_len : i32
    layout.field @prot : i8
    layout.field @exponents : i8
    layout.field @lowest_aligned : i16
    layout.field @reserved : i8 count 16
  }

  // scsi_capacity / scsi_cap16_parse output.
  layout.struct @scsi_capacity_out expect_size 16 {
    layout.field @blocks : i64
    layout.field @block_bytes : i64
  }
}
