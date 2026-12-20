// Notifications (guest/desktop/notify.mlir): the notification record, the
// store and its constants.  Urgencies are evbus's NOTICE_LOW,
// NOTICE_NORMAL and NOTICE_CRITICAL (guest/layout/evbus.mlir).
module {
  layout.const @NOTIFY_MAX = 16         // notifications held
  layout.const @NOTIFY_TITLE = 96       // UTF-8 bytes of a title
  layout.const @NOTIFY_BODY = 192       // UTF-8 bytes of a body
  layout.const @NOTIFY_LISTENERS = 8
  layout.const @NOTIFY_BUS_LISTENERS = 4 // notify_bus_listen
  // Rate limit of shell notices (GCRA): one per NOTIFY_RATE_MS on
  // average, bursts of NOTIFY_BURST.
  layout.const @NOTIFY_RATE_MS = 1000
  layout.const @NOTIFY_BURST = 4

  // Listener events: fn(ctx, what, id).
  layout.const @NOTIFY_ADDED = 1
  layout.const @NOTIFY_CHANGED = 2
  layout.const @NOTIFY_REMOVED = 3

  // Sources (who a notification speaks for; the UI picks its icon).
  layout.const @NOTIFY_SRC_APP = 0      // notify_post
  layout.const @NOTIFY_SRC_SHELL = 1    // EV_NOTICE (shell `notify`)
  layout.const @NOTIFY_SRC_DEVICES = 2
  layout.const @NOTIFY_SRC_DISPLAY = 3
  layout.const @NOTIFY_SRC_NETWORK = 4
  layout.const @NOTIFY_SRC_STORE = 5

  // Coalescing groups: events of a group update the group's notification
  // while it is shown instead of adding another.
  layout.const @NOTIFY_G_NONE = 0
  layout.const @NOTIFY_G_NOTICE = 1
  layout.const @NOTIFY_G_DEV_ADDED = 2
  layout.const @NOTIFY_G_DEV_REMOVED = 3
  layout.const @NOTIFY_G_DISPLAY = 4
  layout.const @NOTIFY_G_NETWORK = 5
  layout.const @NOTIFY_G_STORE_DAMAGE = 6
  layout.const @NOTIFY_G_STORE_ERROR = 7
  layout.const @NOTIFY_GROUPS = 8

  // One notification (notify_snapshot's output).
  layout.struct @notification expect_size 368 {
    layout.field @id : i64              // 1, 2, ... in posting order
    layout.field @urgency : i64         // NOTICE_*
    layout.field @source : i64          // NOTIFY_SRC_*
    layout.field @group : i64           // NOTIFY_G_*
    layout.field @time : i64            // monotonic ns of the post
    layout.field @updated : i64         // monotonic ns of the last change
    layout.field @expires : i64         // monotonic ns, 0: until dismissed
    layout.field @count : i64           // events it stands for
    layout.field @tlen : i64
    layout.field @blen : i64
    layout.field @title : i8 count @NOTIFY_TITLE
    layout.field @body : i8 count @NOTIFY_BODY
  }

  // A coalescing group: its notification (0 none) and the GCRA
  // theoretical arrival time (ns) of its rate limit.
  layout.struct @notify_group expect_size 16 {
    layout.field @id : i64
    layout.field @tat : i64
  }

  // The store: lock, last id issued, records held (in id order),
  // listeners, groups, network state seen on the bus (1 after a loss was
  // reported; the last leased address), counters, the expiry loop's armed
  // deadline (0: none) and wait object, the records.
  layout.struct @notify_store expect_size 6256 {
    layout.field @lock : i32
    layout.field @last_id : i64
    layout.field @n : i64
    layout.field @nlisten : i64
    layout.field @fn : !llvm.ptr count @NOTIFY_LISTENERS
    layout.field @ctx : !llvm.ptr count @NOTIFY_LISTENERS
    layout.field @groups : @notify_group count @NOTIFY_GROUPS
    layout.field @net_lost : i64
    layout.field @net_addr : i64
    layout.field @posted : i64          // notifications added
    layout.field @dropped : i64         // notices refused by the rate limit
    layout.field @lost : i64            // bus events lost (subscriber lag)
    layout.field @armed : i64
    layout.field @wake : @wait
    layout.field @recs : @notification count @NOTIFY_MAX
  }
}
