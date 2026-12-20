// Joint resource controller (guest/core/resctl.mlir).
module {
  // Observations of one period.
  layout.struct @rc_obs expect_size 24 {
    layout.field @qdelay : i64          // mean queue-delay EWMA of the online CPUs, ns
    layout.field @load16 : i64          // runnable tasks per online CPU x 16
    layout.field @mem : i64             // memory pressure level 0..3 (core/pressure.mlir)
  }
  // Controller state and its outputs.
  layout.struct @rc_state expect_size 48 {
    layout.field @cpu : i64             // CPU load level 0 normal, 1 loaded, 2 overloaded
    layout.field @up : i64              // periods in a row above the level
    layout.field @down : i64            // periods in a row below it
    layout.field @level : i64           // background level (output)
    layout.field @ra_shift : i64        // read-ahead window shift (output)
    layout.field @periods : i64
  }
  layout.const @RC_PERIOD_NS = 100000000 // 100 ms
  layout.const @RC_UP = 3               // periods above before a level rises
  layout.const @RC_DOWN = 10            // periods below before it falls
}
