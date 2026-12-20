// SNTP client records (guest/net/sntp.mlir): the civil clock state, the
// NTP message (RFC 4330 §4, big-endian on the wire), the parsed {T2, T3}
// pair, the per-exchange scratch area and the background task argument.
module {
  // Civil (UTC) clock state; also the seqlock-published global @clk.
  layout.struct @sntp_civil expect_size 64 {
    layout.field @synced : i64
    layout.field @base_mono : i64
    layout.field @base_civil : i64
    layout.field @freq_ppb : i64
    layout.field @slew_ppb : i64
    layout.field @slew_end : i64      // monotonic
    layout.field @prev_update : i64   // monotonic
    layout.field @updates : i64
  }

  // NTP message header (RFC 4330 §4); multi-byte fields are big-endian.
  layout.struct @sntp_msg expect_size 48 {
    layout.field @li_vn_mode : i8
    layout.field @stratum : i8
    layout.field @poll : i8
    layout.field @precision : i8
    layout.field @root_delay : i8 count 4
    layout.field @root_disp : i8 count 4
    layout.field @ref_id : i8 count 4
    layout.field @ref_ts : i8 count 8
    layout.field @org_ts : i8 count 8
    layout.field @rx_ts : i8 count 8
    layout.field @tx_ts : i8 count 8
  }

  // sntp_parse_reply output: receive T2 and transmit T3 (NTP format).
  layout.struct @sntp_times expect_size 16 {
    layout.field @t2 : i64
    layout.field @t3 : i64
  }

  // Scratch of one exchange (heap, 256 B).
  layout.struct @sntp_scratch expect_size 256 {
    layout.field @pkt : i8 count 128
    layout.field @snap : @sntp_civil
    layout.field @from : i8 count 16
    layout.field @times : @sntp_times
    layout.field @port : i64
    layout.field @pad0 : i8 count 24
  }

  // Background task argument: the server address of the current round.
  layout.struct @sntp_task_arg expect_size 16 {
    layout.field @addr : i8 count 16
  }
}
