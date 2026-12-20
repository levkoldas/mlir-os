// virtio-scmi records (virtio/scmi.mlir): virtio 1.2 §5.17 message
// buffers and Arm SCMI (DEN0056E) parameter / return blocks, little-endian
// 32-bit words.
module {
  layout.const @SCMI_MSG_MAX = 120      // parameter and return bytes per call
  layout.const @SCMI_RING_SLOTS = 16    // event ring, a power of two
  layout.const @SCMI_PROTO_MAX = 32     // advertised protocol ids recorded
  layout.const @SCMI_BASE = 16          // protocol ids (DEN0056E §4)
  layout.const @SCMI_SYSTEM = 18
  layout.const @SCMI_PERF = 19
  layout.const @SCMI_CLOCK = 20
  layout.const @SCMI_RESET = 22
  layout.const @SCMI_VOLTAGE = 23
  layout.const @SCMI_POWERCAP = 24
  layout.const @SCMI_PINCTRL = 25
  layout.const @SCMI_PINCTRL_NAME = 64  // PINCTRL_NAME_GET name bytes
  layout.const @SCMI_PINCTRL_SETS = 13  // SETTINGS_CONFIGURE configs per call

  // cmdq device-readable part: header, parameters.
  layout.struct @scmi_cmd expect_size 128 {
    layout.field @hdr : i32
    layout.field @params : i8 count 124
  }

  // cmdq device-writable part: header, status, return values.
  layout.struct @scmi_resp expect_size 128 {
    layout.field @hdr : i32
    layout.field @status : i32          // signed
    layout.field @ret : i8 count 120
  }

  // eventq notification buffer.
  layout.struct @scmi_notif expect_size 128 {
    layout.field @hdr : i32
    layout.field @payload : i8 count 124
  }

  // POWER_STATE_SET parameters.
  layout.struct @scmi_power_state_set_p expect_size 12 {
    layout.field @flags : i32           // bit 0 async
    layout.field @domain : i32
    layout.field @state : i32
  }

  // Two-word parameters: {domain, notify_enable}, {sensor_id,
  // notify_enable / sensor_config / flags}.
  layout.struct @scmi_pair_p expect_size 8 {
    layout.field @a : i32
    layout.field @b : i32
  }

  // SENSOR_TRIP_POINT_CONFIG parameters.
  layout.struct @scmi_trip_config_p expect_size 16 {
    layout.field @sensor_id : i32
    layout.field @event_control : i32   // trip point << 4 | ctrl
    layout.field @value_low : i32
    layout.field @value_high : i32
  }

  // BASE_DISCOVER_LIST_PROTOCOLS return values.
  layout.struct @scmi_proto_list expect_size 120 {
    layout.field @num_protocols : i32
    layout.field @ids : i8 count 116    // one byte per id, word-padded
  }

  // SENSOR_DESCRIPTION_GET descriptor (scmi_sensor_list output element).
  layout.struct @scmi_sensor_desc expect_size 28 {
    layout.field @id : i32
    layout.field @attributes_low : i32
    layout.field @attributes_high : i32
    layout.field @name : i8 count 16
  }

  // SENSOR_DESCRIPTION_GET return values (up to 4 descriptors).
  layout.struct @scmi_sensor_desc_ret expect_size 116 {
    layout.field @num_flags : i32       // returned 11:0, remaining 31:16
    layout.field @desc : @scmi_sensor_desc count 4
  }

  // SENSOR_READING_GET return values and scmi_sensor_read output.
  layout.struct @scmi_sensor_reading expect_size 16 {
    layout.field @value : i64           // signed
    layout.field @timestamp : i64
  }

  // scmi_event_pop output.
  layout.struct @scmi_event_info expect_size 24 {
    layout.field @proto : i64
    layout.field @msg : i64
    layout.field @len : i64             // payload bytes
  }

  // Event ring slot.
  layout.struct @scmi_slot expect_size 152 {
    layout.field @proto : i64
    layout.field @msg : i64
    layout.field @len : i64
    layout.field @payload : i8 count 128  // up to 124 used
  }

  // Three- and four-word parameter / return blocks.
  layout.struct @scmi_triple_p expect_size 12 {
    layout.field @a : i32
    layout.field @b : i32
    layout.field @c : i32
  }
  layout.struct @scmi_quad_p expect_size 16 {
    layout.field @a : i32
    layout.field @b : i32
    layout.field @c : i32
    layout.field @d : i32
  }

  // Domain attribute return values (message 3), scmi_domain_attributes
  // output.  CLOCK_ATTRIBUTES (§4.6.2.5).
  layout.struct @scmi_clock_attrs expect_size 24 {
    layout.field @attributes : i32      // 31 rate notify, 1 restricted, 0 on
    layout.field @name : i8 count 16
    layout.field @enable_delay : i32    // us
  }
  // PERFORMANCE_DOMAIN_ATTRIBUTES (§4.5.3.5).
  layout.struct @scmi_perf_attrs expect_size 32 {
    layout.field @attributes : i32      // 31 set limits, 30 set level,
                                        // 29 / 28 limits / level notify
    layout.field @rate_limit : i32
    layout.field @sustained_freq : i32  // kHz
    layout.field @sustained_level : i32
    layout.field @name : i8 count 16
  }
  // RESET_DOMAIN_ATTRIBUTES (§4.8.2.5).
  layout.struct @scmi_reset_attrs expect_size 24 {
    layout.field @attributes : i32      // 31 async, 30 notify
    layout.field @latency : i32         // us, 0xffffffff unknown
    layout.field @name : i8 count 16
  }
  // VOLTAGE_DOMAIN_ATTRIBUTES (§4.9.2.5).
  layout.struct @scmi_voltage_attrs expect_size 20 {
    layout.field @attributes : i32      // 31 async level set
    layout.field @name : i8 count 16
  }
  // POWERCAP_DOMAIN_ATTRIBUTES (§4.10.3.5).
  layout.struct @scmi_powercap_attrs expect_size 56 {
    layout.field @attributes : i32      // 31 cap notify, 30 measurement
                                        // notify, 24:23 unit (2 mW, 1 uW)
    layout.field @name : i8 count 16
    layout.field @min_pai : i32
    layout.field @max_pai : i32
    layout.field @pai_step : i32
    layout.field @min_cap : i32
    layout.field @max_cap : i32
    layout.field @cap_step : i32
    layout.field @sustainable : i32
    layout.field @accuracy : i32
    layout.field @parent : i32
  }

  // PERFORMANCE_DESCRIBE_LEVELS entry (§4.5.3.6), scmi_describe output.
  layout.struct @scmi_perf_level expect_size 20 {
    layout.field @level : i32
    layout.field @power : i32
    layout.field @attributes : i32      // 15:0 transition latency, us
    layout.field @freq : i32            // kHz
    layout.field @index : i32
  }

  // CLOCK_DESCRIBE_RATES / PERFORMANCE_DESCRIBE_LEVELS /
  // VOLTAGE_DESCRIBE_LEVELS return values.
  layout.struct @scmi_describe_ret expect_size 120 {
    layout.field @num_flags : i32       // returned 11:0, segment 12,
                                        // remaining 31:16
    layout.field @entries : i8 count 116
  }

  // SYSTEM_POWER_STATE_NOTIFIER payload (§4.4.3.1).
  layout.struct @scmi_sys_notifier expect_size 16 {
    layout.field @agent_id : i32
    layout.field @flags : i32           // bit 0 graceful
    layout.field @system_state : i32    // 0 shutdown, 1 cold reset, 2 warm
                                        // reset, 3 power-up, 4 suspend
    layout.field @timeout : i32         // ms, graceful shutdown only
  }

  // PINCTRL_ATTRIBUTES return values (§4.11.2.5).
  layout.struct @scmi_pinctrl_attrs_ret expect_size 20 {
    layout.field @attributes : i32      // 31 extended name, 17 GPIO
                                        // function, 16 pin-only function,
                                        // 15:0 pins or groups
    layout.field @name : i8 count 16
  }
  // PINCTRL_NAME_GET return values (§4.11.2.11).
  layout.struct @scmi_pinctrl_name_ret expect_size 68 {
    layout.field @flags : i32
    layout.field @name : i8 count 64
  }
  // scmi_pinctrl_describe output: the attributes and the whole name,
  // NUL-terminated.
  layout.struct @scmi_pinctrl_desc expect_size 68 {
    layout.field @attributes : i32
    layout.field @name : i8 count 64
  }
  // PINCTRL_LIST_ASSOCIATIONS return values (§4.11.2.6).
  layout.struct @scmi_pinctrl_assoc_ret expect_size 120 {
    layout.field @num_flags : i32       // returned 11:0, remaining 31:16
    layout.field @ids : i16 count 58
  }
  // PINCTRL_SETTINGS_GET return values (§4.11.2.7); configs are {type,
  // value} pairs.
  layout.struct @scmi_pinctrl_settings_ret expect_size 120 {
    layout.field @function : i32        // 0xFFFFFFFF: none
    layout.field @num_configs : i32     // returned 7:0, remaining 31:24
    layout.field @configs : @scmi_pair_p count 14
  }
  // PINCTRL_SETTINGS_CONFIGURE parameters (§4.11.2.8).
  layout.struct @scmi_pinctrl_configure_p expect_size 116 {
    layout.field @identifier : i32
    layout.field @function_id : i32
    layout.field @attributes : i32      // 10 function valid, 9:2 configs,
                                        // 1:0 selector
    layout.field @configs : @scmi_pair_p count 13
  }
}
