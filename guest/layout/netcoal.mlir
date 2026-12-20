// Notification coalescing state of one virtio-net receive queue
// (guest/net/netcoal.mlir): the applied parameters and the net_dim tuner
// (Linux lib/dim/net_dim.c) with its measurement window; one per pair
// (MAX_CPUS), each on its own cache lines.
module {
  layout.struct @net_coal expect_size 192 {
    layout.field @adaptive : i64        // 1: the tuner picks the profile
    layout.field @usecs : i64           // applied max_usecs
    layout.field @pkts : i64            // applied max_packets
    layout.field @ix : i64              // profile index
    layout.field @tune : i64            // 0 parked on top, 1 parked tired, 2 right, 3 left
    layout.field @steps_r : i64
    layout.field @steps_l : i64
    layout.field @tired : i64
    layout.field @measuring : i64       // 1: a window is open
    layout.field @pkts_ctr : i64        // frames received (single consumer)
    layout.field @bytes_ctr : i64       // frame bytes received
    layout.field @s_ev : i64            // window start: interrupts
    layout.field @s_pkts : i64          //               frames
    layout.field @s_bytes : i64         //               bytes
    layout.field @s_us : i64            //               time (us)
    layout.field @p_ppms : i64          // previous window: frames / ms
    layout.field @p_bpms : i64          //                  bytes / ms
    layout.field @p_epms : i64          //                  interrupts / ms
    layout.field @pad : i64 count 6      // to 3 cache lines: queues polled on
                                        // different CPUs share none
  }
}
