// System event bus records (guest/core/evbus.mlir): the event a
// subscriber receives, the ring slot that holds it, a subscriber, and the
// event kinds with their payloads.
module {
  layout.const @EVBUS_RING = 256        // slots; a power of two
  layout.const @EVBUS_TEXT = 136        // UTF-8 bytes of an event's text

  // One event (evbus_next's output).
  layout.struct @evbus_event expect_size 184 {
    layout.field @seq : i64             // 1, 2, ... in posting order
    layout.field @time : i64            // monotonic ns at the post
    layout.field @kind : i64            // EV_*
    layout.field @a : i64               // payload, per kind (below)
    layout.field @b : i64
    layout.field @tlen : i64            // bytes of text
    layout.field @text : i8 count @EVBUS_TEXT
  }

  // Ring slot: the event and its state word (seq << 1 | writing; 0 never
  // written).
  layout.struct @evbus_slot expect_size 192 {
    layout.field @state : i64
    layout.field @ev : @evbus_event
  }

  // Subscriber (evbus_subscribe): its cursor, and while it sleeps its
  // entry on the bus's sleeper list, its wait object and deadline record.
  layout.struct @evbus_sub expect_size 136 {
    layout.field @next : i64            // sequence number it reads next
    layout.field @lost : i64            // events skipped, not yet reported
    layout.field @asleep : i64          // 1 while on the sleeper list
    layout.field @node : @ilist_node
    layout.field @wait : @wait
    layout.field @dl : @wait_deadline
  }

  // Event kinds; a and b per kind, text as noted (empty otherwise).
  layout.const @EV_DEVICE_ADDED = 1     // a virtio device id, b PCI BDF;
                                        // text the driver's name
  layout.const @EV_DEVICE_REMOVED = 2   // as EV_DEVICE_ADDED
  layout.const @EV_HOTPLUG = 3          // a port BDF of the PCIe slot, b
                                        // functions configured (slot on)
                                        // or 0 (slot off)
  layout.const @EV_DISPLAY_CONNECTED = 4 // a scanout, b 1 connected, 0
                                        // disconnected
  layout.const @EV_DISPLAY_RESIZED = 5  // a width, b height (scanout 0)
  layout.const @EV_LINK_UP = 6          // a queue pairs of the NIC
  layout.const @EV_LINK_DOWN = 7
  layout.const @EV_DHCP_LEASE = 8       // a IPv4 address (host order), b
                                        // lease seconds
  layout.const @EV_DHCP_LOST = 9        // a IPv4 address (host order)
  layout.const @EV_NTP_SYNC = 10        // a offset applied (ns), b civil
                                        // time (Unix seconds)
  layout.const @EV_STORE_DEGRADED = 11  // a LBA of a damaged extent copy
  layout.const @EV_STORE_ERROR = 12     // a LBA of an extent without a good
                                        // copy, b the errno (negative)
  layout.const @EV_AUDIO_ADDED = 13     // a PCI BDF of the sound device
  layout.const @EV_AUDIO_REMOVED = 14   // a PCI BDF
  layout.const @EV_NOTICE = 15          // a urgency (NOTICE_*), b title
                                        // bytes: text = title then body
  layout.const @EV_VOLUME = 16          // a master volume 0..100, b 1 muted
  layout.const @EV_IP6_ADDR = 17        // an IPv6 address passed DAD and was
                                        // assigned: a 1 link-local, 0 other,
                                        // b its prefix length (0..128)
  layout.const @NOTICE_LOW = 0
  layout.const @NOTICE_NORMAL = 1
  layout.const @NOTICE_CRITICAL = 2
}
