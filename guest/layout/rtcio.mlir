// virtio-rtc records and constants (virtio/rtcio.mlir): virtio 1.4
// §5.23 / Linux include/uapi/linux/virtio_rtc.h, little endian.
module {
  // Feature bit VIRTIO_RTC_F_ALARM (0), as a mask.
  layout.const @RTC_F_ALARM = 1

  // Message types: read requests, control requests, alarmq notification.
  layout.const @RTC_REQ_READ = 1                  // 0x0001
  layout.const @RTC_REQ_CFG = 4096                // 0x1000
  layout.const @RTC_REQ_CLOCK_CAP = 4097          // 0x1001
  layout.const @RTC_REQ_READ_ALARM = 4099         // 0x1003
  layout.const @RTC_REQ_SET_ALARM = 4100          // 0x1004
  layout.const @RTC_REQ_SET_ALARM_ENABLED = 4101  // 0x1005
  layout.const @RTC_NOTIF_ALARM = 8192            // 0x2000

  // CLOCK_CAP flags: VIRTIO_RTC_FLAG_ALARM_CAP; READ_ALARM / SET_ALARM /
  // SET_ALARM_ENABLED flags: VIRTIO_RTC_FLAG_ALARM_ENABLED.
  layout.const @RTC_FLAG_ALARM_CAP = 1
  layout.const @RTC_FLAG_ALARM_ENABLED = 1

  // Alarmq notification buffers kept posted.
  layout.const @RTC_ALARM_BUFS = 4
  // Wall-clock slew: one nanosecond of correction per RTC_SLEW_DIV
  // nanoseconds elapsed (500 ppm), and the resync period (60 s).
  layout.const @RTC_SLEW_DIV = 2000
  layout.const @RTC_RESYNC_NS = 60000000000

  // Requests with a clock id at 8: READ, CLOCK_CAP, READ_ALARM,
  // SET_ALARM_ENABLED (flags at 10), CFG (no parameters).  Every requestq
  // block is 24 bytes; the device ignores the space past the message
  // (§5.23.6.2).
  layout.struct @rtc_req expect_size 24 {
    layout.field @type : i16
    layout.field @rsvd : i16 count 3
    layout.field @clock : i16
    layout.field @flags : i8
    layout.field @pad : i8 count 13
  }

  // SET_ALARM: le64 alarm_time, le16 clock_id, u8 flags.
  layout.struct @rtc_req_alarm expect_size 24 {
    layout.field @type : i16
    layout.field @rsvd : i16 count 3
    layout.field @time : i64
    layout.field @clock : i16
    layout.field @flags : i8
    layout.field @pad : i8 count 5
  }

  // Response head {u8 status, 7 reserved}, then the payload: READ le64
  // clock_reading at 8; READ_ALARM le64 alarm_time at 8, u8 flags at 16.
  layout.struct @rtc_resp expect_size 24 {
    layout.field @status : i8
    layout.field @rsvd : i8 count 7
    layout.field @data : i64
    layout.field @flags : i8
    layout.field @pad : i8 count 7
  }

  // CFG response: le16 num_clocks.
  layout.struct @rtc_resp_cfg expect_size 24 {
    layout.field @status : i8
    layout.field @rsvd : i8 count 7
    layout.field @num_clocks : i16
    layout.field @pad : i16 count 7
  }

  // CLOCK_CAP response: u8 type, u8 leap_second_smearing, u8 flags.
  layout.struct @rtc_resp_cap expect_size 24 {
    layout.field @status : i8
    layout.field @rsvd : i8 count 7
    layout.field @type : i8
    layout.field @smearing : i8
    layout.field @flags : i8
    layout.field @pad : i8 count 13
  }

  // Alarmq notification (device-writable): {le16 msg_type, 6 reserved,
  // le16 clock_id, 6 reserved}.
  layout.struct @rtc_notif expect_size 16 {
    layout.field @type : i16
    layout.field @rsvd : i16 count 3
    layout.field @clock : i16
    layout.field @pad : i16 count 3
  }
}
