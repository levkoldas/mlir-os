// virtio-input records (virtio/vinputio.mlir), per-device evdev state
// (io/uidev.mlir) and the native UI event model (io/ui.mlir,
// io/uikeymap.mlir).
module {
  // Device kind bits (input_dev_kind).
  layout.const @VIN_KBD = 1             // EV_KEY with KEY_A
  layout.const @VIN_ABS = 2             // EV_ABS: absolute pointer (tablet)
  layout.const @VIN_LED = 4             // EV_LED
  layout.const @VIN_REL = 8             // EV_REL with REL_X: relative pointer (mouse)

  // Linux input-event-codes.h limits and codes used here.
  layout.const @EV_SYN = 0
  layout.const @EV_KEY = 1
  layout.const @EV_REL = 2
  layout.const @EV_ABS = 3
  layout.const @SYN_REPORT = 0
  layout.const @SYN_DROPPED = 3
  layout.const @KEY_CNT = 768           // KEY_MAX 0x2ff + 1
  layout.const @ABS_CNT = 64            // ABS_MAX 0x3f + 1
  layout.const @REL_CNT = 16            // REL_MAX 0x0f + 1
  layout.const @REL_HWHEEL = 6
  layout.const @REL_WHEEL = 8
  layout.const @BTN_MOUSE = 272         // BTN_LEFT 0x110 .. BTN_TASK 0x117
  layout.const @UIDEV_PEND = 32         // events buffered per frame
  layout.const @LED_NUML = 0            // EV_LED codes
  layout.const @LED_CAPSL = 1

  // virtio_input_event (§5.8.6), little endian.
  layout.struct @vin_event expect_size 8 {
    layout.field @type : i16
    layout.field @code : i16
    layout.field @value : i32
  }

  // statusq LED report: {EV_LED led on, EV_SYN 0 0}.
  layout.struct @vin_led_report expect_size 16 {
    layout.field @ev : @vin_event count 2
  }

  // Configuration string: length, then up to 63 bytes and a NUL.
  layout.struct @vin_str expect_size 72 {
    layout.field @len : i64
    layout.field @bytes : i8 count 64
  }

  // Axis range from ABS_INFO.
  layout.struct @vin_abs expect_size 16 {
    layout.field @min : i64
    layout.field @max : i64
  }

  // ID_DEVIDS payload (§5.8.5 struct virtio_input_devids).
  layout.struct @vin_devids expect_size 8 {
    layout.field @bustype : i16
    layout.field @vendor : i16
    layout.field @product : i16
    layout.field @version : i16
  }

  // Pointer snapshot (input_pointer), taken from the device's evdev state
  // (@uidev) after every EV_SYN: ABS_X / ABS_Y values, REL_X / REL_Y and
  // wheel totals, BTN_LEFT..BTN_TASK held as bits 0..7, and the number of
  // SYN_REPORT frames applied.
  layout.struct @vin_ptr expect_size 64 {
    layout.field @x : i64
    layout.field @y : i64
    layout.field @rx : i64
    layout.field @ry : i64
    layout.field @wheel : i64
    layout.field @hwheel : i64
    layout.field @buttons : i64
    layout.field @packets : i64
  }

  // Per-device evdev state (io/uidev.mlir): what the device reported up to
  // its last SYN_REPORT, and the frame being collected.
  layout.struct @uidev expect_size 816 {
    layout.field @index : i64           // device index (UI events' device)
    layout.field @kind : i64            // VIN_* bits
    layout.field @dropping : i64        // 1: discarding up to SYN_REPORT
    layout.field @frames : i64          // SYN_REPORT frames applied
    layout.field @drops : i64           // frames lost (SYN_DROPPED, overflow)
    layout.field @npend : i64           // events in @pend
    layout.field @keys : i64 count 12   // key/button bitmap, KEY_CNT bits
    layout.field @abs : i32 count @ABS_CNT  // absolute axis values
    layout.field @absr : @vin_abs count 2   // ABS_X, ABS_Y ranges
    layout.field @rel : i64 count @REL_CNT  // relative axis totals
    layout.field @pend : @vin_event count @UIDEV_PEND
  }

  // Device object, one per bound device.
  layout.struct @vin_dev expect_size 1088 {
    layout.field @vdev : !llvm.ptr
    layout.field @eventq : !llvm.ptr
    layout.field @statusq : !llvm.ptr
    layout.field @bufs : !llvm.ptr      // @vin_event[VIN_NBUF] event buffers
    layout.field @err : i64             // first failed buffer repost, 0 none
    layout.field @name : @vin_str
    layout.field @serial : @vin_str
    layout.field @st : @uidev
    layout.field @ids : @vin_devids
    layout.field @props : i64           // PROP_BITS bits 0..63
    layout.field @ptr_seq : i64         // seqlock of @ptr: odd while written
    layout.field @ptr : @vin_ptr        // published after every EV_SYN
  }
  layout.const @VIN_NBUF = 64           // eventq buffers (at most the queue size)

  // Device configuration space (§5.8.5).
  layout.struct @vin_cfg expect_size 136 {
    layout.field @select : i8
    layout.field @subsel : i8
    layout.field @size : i8
    layout.field @rsvd : i8 count 5
    layout.field @u : i8 count 128
  }

  // ABS_INFO payload of @vin_cfg::@u.
  layout.struct @vin_absinfo expect_size 20 {
    layout.field @min : i32
    layout.field @max : i32
    layout.field @fuzz : i32
    layout.field @flat : i32
    layout.field @res : i32
  }

  // Modifier bits: the seat's state (io/ui.mlir), carried by every event.
  // A modifier bit is set while one of its keys is held on any keyboard,
  // a lock bit toggles on its key's press.
  layout.const @UI_MOD_LSHIFT = 1       // Shift_L
  layout.const @UI_MOD_RSHIFT = 2       // Shift_R
  layout.const @UI_MOD_SHIFT = 3
  layout.const @UI_MOD_CAPS = 4         // Caps_Lock (toggled)
  layout.const @UI_MOD_LCTRL = 8
  layout.const @UI_MOD_RCTRL = 16
  layout.const @UI_MOD_CTRL = 24
  layout.const @UI_MOD_ALT = 32         // Alt_L
  layout.const @UI_MOD_ALTGR = 64       // Alt_R, the AltGr dead keys
  layout.const @UI_MOD_LMETA = 128      // Super_L (KEY_LEFTMETA)
  layout.const @UI_MOD_RMETA = 256      // Super_R (KEY_RIGHTMETA)
  layout.const @UI_MOD_META = 384
  layout.const @UI_MOD_NUM = 512        // Num_Lock (toggled)
  layout.const @UI_MOD_BITS = 10        // bits 0..9
  layout.const @UI_MOD_LOCKS = 516      // CAPS | NUM
  // ui_key's lock report: the locks a key toggled (UI_MOD_CAPS / NUM) and,
  // shifted left by UI_LOCK_SHIFT, the seat's locks after it.
  layout.const @UI_LOCK_SHIFT = 16

  // Keymap (io/uikeymap.mlir): codes with a layout entry, codes with a name.
  layout.const @UI_KEYMAP_CODES = 192
  layout.const @UI_KEY_NAMES = 256

  // Key repeat (io/ui.mlir): the last pressed key that is no modifier or
  // lock repeats for the focused target after UI_REPEAT_DELAY_NS, then
  // every UI_REPEAT_PERIOD_NS (600 ms and 25/s: the X server's default
  // 660 ms / 25 Hz as KDE Plasma, Hyprland and niri round it).
  layout.const @UI_REPEAT_DELAY_NS = 600000000
  layout.const @UI_REPEAT_PERIOD_NS = 40000000

  // Dead keys (io/uikeymap.mlir): ui_keymap returns UI_DEAD_BASE + accent.
  layout.const @UI_DEAD_BASE = 1114112  // 0x110000, past Unicode
  layout.const @UI_ACC_GRAVE = 1
  layout.const @UI_ACC_ACUTE = 2
  layout.const @UI_ACC_CIRCUMFLEX = 3
  layout.const @UI_ACC_TILDE = 4
  layout.const @UI_ACC_DIAERESIS = 5

  // UI event types.
  layout.const @UI_EV_KEY = 1           // code, value 0 up / 1 down / 2 repeat
  layout.const @UI_EV_TEXT = 2          // code = UTF-8 bytes in @text
  layout.const @UI_EV_MOTION = 3        // x, y after; dx, dy pixels moved
  layout.const @UI_EV_BUTTON = 4        // code BTN_*, value 0 up / 1 down
  layout.const @UI_EV_WHEEL = 5         // dy vertical, dx horizontal detents
  layout.const @UI_EV_WAKE = 6          // ui_wake: no payload

  // One UI event (ui_event_next).
  layout.struct @ui_event expect_size 32 {
    layout.field @type : i8             // UI_EV_*
    layout.field @device : i8           // input device index
    layout.field @mods : i16            // UI_MOD_* of the seat
    layout.field @code : i32
    layout.field @value : i32
    layout.field @x : i32               // pointer position (display pixels)
    layout.field @y : i32
    layout.field @dx : i32              // button: the click count
    layout.field @dy : i32
    layout.field @text : i8 count 4     // UTF-8 of one code point
  }

  // Focus targets (ui_target_open); target 0 is the console.
  layout.const @UI_TARGETS = 4
  layout.const @UI_TARGET_EVENTS = 64   // a power of two
  layout.const @UI_T_OPEN = 1
  layout.const @UI_T_NOTEXT = 2         // text input disabled
  layout.const @UI_T_CONSOLE = 4        // text goes to the character queue

  layout.struct @ui_target expect_size 2112 {
    layout.field @flags : i64           // UI_T_* bits
    layout.field @head : i64            // events queued (free-running)
    layout.field @tail : i64            // events read
    layout.field @dropped : i64         // events refused on a full queue
    layout.field @wait : @wait          // signalled on every queued event
    layout.field @ev : @ui_event count @UI_TARGET_EVENTS
  }

  // Gesture history (io/ui.mlir): the last UI_GESTURE_SAMPLES pointer
  // samples, one per position change or button transition, whatever the
  // event queues coalesced; clicks of one button within UI_CLICK_NS and
  // UI_CLICK_PX of the previous press count up (GTK's
  // gtk-double-click-time 400 ms and gtk-double-click-distance 5 px).
  layout.const @UI_GESTURE_SAMPLES = 64  // a power of two
  layout.const @UI_CLICK_NS = 400000000
  layout.const @UI_CLICK_PX = 5
  layout.const @UI_FLING_NS = 100000000  // velocity horizon (ui_gesture)
  layout.struct @ui_sample expect_size 24 {
    layout.field @t : i64               // monotonic_ns
    layout.field @x : i32               // pointer position after it
    layout.field @y : i32
    layout.field @buttons : i32         // bit k: BTN_MOUSE + k held
    layout.field @device : i32
  }

  // UI state (io/ui.mlir), one instance.
  layout.struct @ui expect_size 10288 {
    layout.field @lock : i32            // spin_lock_irqsave
    layout.field @pad0 : i32
    layout.field @focus : i64           // focused target
    layout.field @dead : i64            // pending dead key accent, 0 none
    layout.field @px : i64              // pointer position
    layout.field @py : i64
    layout.field @buttons : i64         // bit k: BTN_MOUSE + k held
    layout.field @dw : i64              // display size
    layout.field @dh : i64
    layout.field @pgen : i64            // pointer position changes
    layout.field @mods : i64            // UI_MOD_* seat state
    layout.field @listen_fn : !llvm.ptr // pointer listener fn(ctx), null none
    layout.field @listen_ctx : !llvm.ptr
    layout.field @targets : @ui_target count @UI_TARGETS
    layout.field @ghead : i64           // samples recorded (free-running)
    layout.field @press : i64           // ghead at the last button press
    layout.field @click_t : i64         // the last press: time, code, place
    layout.field @click_code : i64
    layout.field @click_x : i64
    layout.field @click_y : i64
    layout.field @clicks : i64          // its click count
    layout.field @pad1 : i64
    layout.field @gs : @ui_sample count @UI_GESTURE_SAMPLES
    layout.field @held : i32 count @UI_MOD_BITS  // keys held per modifier bit
    layout.field @pad2 : i32 count 2
    layout.field @kpnav : i64           // bit k: keypad key 71 + k pressed
                                        // as its navigation key
    layout.field @rep_key : i64         // repeating key's code, -1 none
    layout.field @rep_code : i64        // the code its events carry
    layout.field @rep_dev : i64
    layout.field @rep_due : i64         // next repeat (monotonic ns)
    layout.field @rep_armed : i64       // 1: @rep_timer queued or running
    layout.field @rep_timer : @timer
  }
}
