// Device shell commands (guest/apps/commands.txt): fs, p9, gpio, i2c, spi,
// scmi and nsm expose the host-export, bus and platform drivers of
// guest/virtio to the operator.  Each is `fn(stage context) -> status` over
// the shell's output API (apps/shell.mlir); bad arguments print the usage
// line @sh_usage_<cmd> (status 2), a missing device fails with
// "<cmd>: ENODEV" and a failed request with its errno name (status 1).
//
//   fs info | ls [path] | stat <path> | cat <path> | write <path> <off> <text>
//      | import <path>
//       virtio-fs (virtio/fs.mlir).  info: tag, max_write, the driver's
//       counters (requests, attribute and dentry cache hits, notifications
//       applied, DAX mappings set up and removed, bytes through the DAX
//       window), whether notifications are on and the DAX window's 2 MiB
//       slots.  A path resolves by one LOOKUP per '/'-separated component
//       from the root (a valid cached dentry answers without one), each
//       intermediate node forgotten once its child is found: O(components)
//       requests.
//       ls pages READDIR by the last entry's offset (skipping . and ..);
//       cat streams 4 KiB READs; write sends the remaining arguments joined
//       by single spaces at byte offset <off>.
//       import copies the file into the default object store as an
//       imported object (store/origin.mlir: origin volume = xxh64 of the
//       export tag, origin id = xxh64 of the path), so a second import of
//       the path rewrites the same object; prints "0x<id> <n> bytes
//       imported".
//   p9 info | stat <path> | cat <path>
//       9P2000.L (virtio/p9.mlir): Twalk, Tgetattr size, Tlopen + Tread in
//       4 KiB steps, Tclunk.
//   gpio ls | get <line> | set <line> <0|1> | dir <line> <none|out|in>
//       | wait <line> <rising|falling|both|high|low> [timeout-ms [stable]]
//       virtio-gpio (virtio/gpio.mlir).  set writes the value, then makes
//       the line an output (Linux gpio_direction_output order).  wait
//       enables the trigger, unmasks the line, sleeps until it fires
//       (gpio_irq_wait, default 10 s) and, with stable > 0, samples the line
//       every 1 ms through gpio_debounce: the event's level (high for
//       rising/high, low for falling/low, the opposite of the level before
//       arming for both) must hold for `stable` consecutive samples
//       ("settled"); the pre-event level holding as long is a glitch.  The
//       trigger is disabled afterwards.  O(stable) samples.
//   i2c scan | read <addr> <n> [reg] | write <addr> <byte>...
//       virtio-i2c (virtio/i2c.mlir).  scan: SMBus Quick (a zero-length
//       write) to 0x08..0x77, the acknowledging addresses; read with a
//       register is one group {write reg, read n} joined by a repeated
//       START (the random read of AT24-style devices); n <= 256, at most
//       64 bytes written.
//   spi info | xfer [-m mode] [-f hz] <cs> <byte>...
//       virtio-spi (virtio/spi.mlir): one full-duplex transfer of 8-bit
//       words (default mode 0, 1 MHz), its head checked against the
//       controller's configuration (spi_head_check) before it is sent; the
//       bytes clocked in.
//   scmi info | sensors | sensor <id> <on|off>
//       | trip <id> <tp> <off|rising|falling|both> <value>
//       | power <domain> [on|off|<state> | notify <on|off>] | wait [timeout-ms]
//       Arm SCMI (DEN0056E) over virtio-scmi (virtio/scmi.mlir): vendor,
//       protocol versions and whether each protocol's notification command
//       is implemented (PROTOCOL_MESSAGE_ATTRIBUTES); sensor readings as
//       value x 10^unit-exponent in the sensor's unit (§4.7.2.5.1:
//       sensor_attributes_high bits 7:0 type, 15:11 signed exponent);
//       trip points (enabling the sensor's trip point notifications); power
//       states (ON 0, OFF 0x40000000); wait prints the next notification
//       (default 5 s).
//   scmi clock | perf | reset | voltage | powercap [<id> ...]
//       Without an id, one line per clock / domain / zone of the
//       protocol (PROTOCOL_ATTRIBUTES count; a protocol the platform did
//       not advertise fails EOPNOTSUPP): name, current rate / level and
//       limits / latency / voltage and mode / cap, PAI and power, and the
//       described rates or levels (a count, or low-high/step for a
//       segment).  With an id: clock <id> on|off|<hz> (CLOCK_CONFIG_SET,
//       CLOCK_RATE_SET to the closest rate), perf <d> <level> | limits
//       <max> <min>, reset <d> (autonomous architectural cold reset),
//       voltage <d> on|off|<uV>, powercap <d> <cap> | pai <us>, each
//       printing the domain's line afterwards; notify <on|off> (clock
//       rate, perf limits|level, reset, power cap) and powercap <d> watch
//       <low> <high> | off (measurement band) enable the notifications
//       `scmi wait` prints.  O(domains x described entries).
//       info adds the system power state (SYSTEM_POWER_STATE_GET) to the
//       0x12 line and the pin, group and function counts to the 0x19 line.
//   scmi pins | pin set <pin> <config|function> <value|none>
//       | pin <request|release> <pin>
//       Pin control (virtio/scmi_ext.mlir): pins lists every pin (name,
//       selected function, each config type and value of
//       PINCTRL_SETTINGS_GET, Table 24 names), every group (its pins and
//       function) and every function (GPIO, its pins when pin-only, else its
//       groups).  pin set configures one Table 24 type by name (input-value
//       is read-only) or selects a function by id ("none": no function),
//       then prints the pin's line; request / release take or give up
//       exclusive control.  O(pins x config types + groups + functions)
//       requests.
//   nsm describe | pcr <index> | lock <index> | lockrange <n> | random [n]
//       | attest [nonce-hex] | extend <index> <hex>
//       Nitro Secure Module requests (virtio/nsm.mlir).  A response prints
//       in CBOR diagnostic notation (RFC 8949 §8; floats as their IEEE 754
//       bits) by an iterative walk with an explicit container stack of
//       depth 16: O(response) time, O(1) space.  An {"Error": name}
//       response fails with its errno; random prints n (default 32) of the
//       bytes in hex.  attest requests an attestation document (the nonce
//       up to 512 bytes, user data and public key null) and prints
//       "attestation document <n> bytes sha256 <hex>"; extend extends PCR
//       <index> by up to 512 bytes and prints "pcr <index> <new value hex>".
module {
  llvm.mlir.global external constant @sh_usage_fs() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_p9() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_gpio() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_i2c() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_spi() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_scmi() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_nsm() : !llvm.array<0 x i8>
  llvm.mlir.global external @scmi_events_lost() : i64

  llvm.mlir.global internal constant @hexdig("0123456789abcdef")
  llvm.mlir.global internal constant @s_empty("\00")
  llvm.mlir.global internal constant @s_q("?\00")
  llvm.mlir.global internal constant @s_0x("0x\00")
  llvm.mlir.global internal constant @s_sep(", \00")
  llvm.mlir.global internal constant @s_colon(": \00")
  llvm.mlir.global internal constant @s_written(" bytes written\0A\00")
  // Subcommand words (NUL-separated, an empty word ends the list) and per
  // subcommand the accepted argc range [lo, hi].
  llvm.mlir.global internal constant @w_onoff("off\00on\00\00")
  llvm.mlir.global internal constant @n_fs("fs\00")
  llvm.mlir.global internal constant @w_fs("info\00ls\00stat\00cat\00write\00import\00\00")
  llvm.mlir.global internal constant @a_fs(dense<[2, 2, 2, 3, 3, 3, 3, 3, 5, 255, 3, 3]> : tensor<12xi64>) : !llvm.array<12 x i64>
  llvm.mlir.global internal constant @n_p9("p9\00")
  llvm.mlir.global internal constant @w_p9("info\00stat\00cat\00\00")
  llvm.mlir.global internal constant @a_p9(dense<[2, 2, 3, 3, 3, 3]> : tensor<6xi64>) : !llvm.array<6 x i64>
  llvm.mlir.global internal constant @n_gpio("gpio\00")
  llvm.mlir.global internal constant @w_gpio("ls\00get\00set\00dir\00wait\00\00")
  llvm.mlir.global internal constant @a_gpio(dense<[2, 2, 3, 3, 4, 4, 4, 4, 4, 6]> : tensor<10xi64>) : !llvm.array<10 x i64>
  llvm.mlir.global internal constant @n_i2c("i2c\00")
  llvm.mlir.global internal constant @w_i2c("scan\00read\00write\00\00")
  llvm.mlir.global internal constant @a_i2c(dense<[2, 2, 4, 5, 4, 67]> : tensor<6xi64>) : !llvm.array<6 x i64>
  llvm.mlir.global internal constant @n_spi("spi\00")
  llvm.mlir.global internal constant @w_spi("info\00xfer\00\00")
  llvm.mlir.global internal constant @a_spi(dense<[2, 2, 4, 255]> : tensor<4xi64>) : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @n_scmi("scmi\00")
  llvm.mlir.global internal constant @w_scmi("info\00sensors\00sensor\00trip\00power\00wait\00clock\00perf\00reset\00voltage\00powercap\00pins\00pin\00\00")
  llvm.mlir.global internal constant @a_scmi(dense<[2, 2, 2, 2, 4, 4, 6, 6, 3, 5, 2, 3, 2, 5, 2, 6, 2, 5, 2, 4, 2, 6, 2, 2, 4, 6]> : tensor<26xi64>) : !llvm.array<26 x i64>
  llvm.mlir.global internal constant @n_nsm("nsm\00")
  llvm.mlir.global internal constant @w_nsm("describe\00pcr\00lock\00lockrange\00random\00attest\00extend\00\00")
  llvm.mlir.global internal constant @a_nsm(dense<[2, 2, 3, 3, 3, 3, 3, 3, 2, 3, 2, 3, 4, 4]> : tensor<14xi64>) : !llvm.array<14 x i64>

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_puti(!llvm.ptr, i64) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_putpad(!llvm.ptr, i64, i64, i8) -> i64
  llvm.func @sh_puts_pad(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_putfrac(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_errname(i64) -> !llvm.ptr
  func.func private @sh_arg_i64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @sh_arg_join(!llvm.ptr, i64, i1) -> (!llvm.ptr, i64)
  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @sh_arg_word(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @sh_word_nth(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @sh_arg_shape(!llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @be16_ld(!llvm.ptr) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64
  func.func private @be64_ld(!llvm.ptr) -> i64

  //===-- output and argument helpers ------------------------------------===//

  func.func private @str(%ctx: !llvm.ptr, %s: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @chr(%ctx: !llvm.ptr, %c: i8) {
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }
  func.func private @nl(%ctx: !llvm.ptr) {
    %c = arith.constant 10 : i8
    func.call @chr(%ctx, %c) : (!llvm.ptr, i8) -> ()
    return
  }
  func.func private @sp(%ctx: !llvm.ptr) {
    %c = arith.constant 32 : i8
    func.call @chr(%ctx, %c) : (!llvm.ptr, i8) -> ()
    return
  }
  func.func private @num(%ctx: !llvm.ptr, %v: i64) {
    %r = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }
  func.func private @inum(%ctx: !llvm.ptr, %v: i64) {
    %r = llvm.call @sh_puti(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }
  // "0x" and v in hex.
  func.func private @hex(%ctx: !llvm.ptr, %v: i64) {
    %p = llvm.mlir.addressof @s_0x : !llvm.ptr
    func.call @str(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
    %r = llvm.call @sh_puthex(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }
  // v right-aligned in `width` columns.
  func.func private @pad(%ctx: !llvm.ptr, %v: i64, %width: i64) {
    %sp = arith.constant 32 : i8
    %r = llvm.call @sh_putpad(%ctx, %v, %width, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
    return
  }
  // Label, value, newline.
  func.func private @line(%ctx: !llvm.ptr, %label: !llvm.ptr, %v: i64) {
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %v) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }
  // Two lowercase hex digits of byte b.
  func.func private @byte(%ctx: !llvm.ptr, %b: i64) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %hex = llvm.mlir.addressof @hexdig : !llvm.ptr
    %h = arith.shrui %b, %c4 : i64
    %hi = arith.andi %h, %c15 : i64
    %lo = arith.andi %b, %c15 : i64
    %hp = llvm.getelementptr %hex[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %hex[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w1 = llvm.call @sh_write(%ctx, %hp, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %w2 = llvm.call @sh_write(%ctx, %lp, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }
  func.func private @load_u8(%p: !llvm.ptr, %i: i64) -> i64 {
    %bp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %bp : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }
  // n bytes in hex, then a newline: spaced 16 per line, or packed 32 per
  // line.
  func.func private @hexdump(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64, %spaced: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %per = arith.select %spaced, %c16, %c32 : i64
    %last = arith.subi %per, %c1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %col = arith.remui %i, %per : i64
      %mid = arith.cmpi ne, %col, %c0 : i64
      %gap = arith.andi %mid, %spaced : i1
      scf.if %gap {
        func.call @sp(%ctx) : (!llvm.ptr) -> ()
      }
      %b = func.call @load_u8(%p, %i) : (!llvm.ptr, i64) -> i64
      func.call @byte(%ctx, %b) : (!llvm.ptr, i64) -> ()
      %eol = arith.cmpi eq, %col, %last : i64
      scf.if %eol {
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
    }
    %tail = arith.remui %n, %per : i64
    %open = arith.cmpi ne, %tail, %c0 : i64
    scf.if %open {
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return
  }

  // Arguments from..argc-1 as bytes (each <= 255) into buf (cap bytes):
  // the count, or -EINVAL.
  func.func private @argbytes(%ctx: !llvm.ptr, %from: i64, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %n = arith.subi %argc, %from : i64
    %fits = arith.cmpi ule, %n, %cap : i64
    %r = scf.if %fits -> (i64) {
      %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %k = arith.addi %from, %i : i64
        %v:2 = func.call @sh_arg_u64(%ctx, %k) : (!llvm.ptr, i64) -> (i64, i64)
        %perr = arith.cmpi ne, %v#1, %c0 : i64
        %over = arith.cmpi ugt, %v#0, %c255 : i64
        %wrong = arith.ori %perr, %over : i1
        %v8 = arith.trunci %v#0 : i64 to i8
        %dp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v8, %dp : i8, !llvm.ptr
        %w = arith.extui %wrong : i1 to i64
        %b2 = arith.ori %b, %w : i64
        scf.yield %b2 : i64
      }
      %ok = arith.cmpi eq, %bad, %c0 : i64
      %x = arith.select %ok, %n, %einval : i64
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  func.func private @usage(%ctx: !llvm.ptr, %u: !llvm.ptr) -> i64 {
    %r = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func private @fail(%ctx: !llvm.ptr, %name: !llvm.ptr, %err: i64) -> i64 {
    %r = llvm.call @sh_fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // 0 for err >= 0, else the failure status.
  func.func private @check(%ctx: !llvm.ptr, %name: !llvm.ptr, %err: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi slt, %err, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = func.call @fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  //===-- fs ---------------------------------------------------------------===//

  llvm.func @fs_present() -> i1
  llvm.func @fs_tag() -> !llvm.ptr
  llvm.func @fs_max_write() -> i64
  llvm.func @fs_stat(i64) -> i64
  llvm.func @fs_notifications() -> i1
  llvm.func @fs_dax_slots() -> i64
  llvm.func @fs_lookup(i64, !llvm.ptr) -> i64
  llvm.func @fs_forget(i64, i64)
  llvm.func @fs_getattr(i64, !llvm.ptr) -> i64
  llvm.func @fs_open(i64, i64) -> i64
  llvm.func @fs_release(i64, i64) -> i64
  llvm.func @fs_opendir(i64) -> i64
  llvm.func @fs_releasedir(i64, i64) -> i64
  llvm.func @fs_read(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @fs_write(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @fs_readdir(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @fs_dirent(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @s_fs_tag("tag \00")
  llvm.mlir.global internal constant @s_fs_maxw("max_write \00")
  llvm.mlir.global internal constant @s_fs_req("requests \00")
  llvm.mlir.global internal constant @s_fs_hits("cache_hits \00")
  llvm.mlir.global internal constant @s_fs_dhits("dentry_hits \00")
  llvm.mlir.global internal constant @s_fs_notif("notifications \00")
  llvm.mlir.global internal constant @s_fs_napplied("notifications_applied \00")
  llvm.mlir.global internal constant @s_fs_dax("dax_slots \00")
  llvm.mlir.global internal constant @s_fs_maps("dax_mappings \00")
  llvm.mlir.global internal constant @s_fs_unmaps("dax_removed \00")
  llvm.mlir.global internal constant @s_fs_daxb("dax_bytes \00")
  llvm.mlir.global internal constant @s_type("type \00")
  llvm.mlir.global internal constant @s_size("size \00")
  llvm.mlir.global internal constant @s_mode("mode \00")
  // File types by S_IFMT >> 12 (0..15).
  llvm.mlir.global internal constant @w_ftype("other\00fifo\00chr\00other\00dir\00other\00blk\00other\00file\00other\00link\00other\00socket\00other\00other\00other\00\00")

  // Drops the lookup a resolved node other than the root holds.
  func.func private @fs_put(%node: i64) {
    %c1 = arith.constant 1 : i64
    %held = arith.cmpi sgt, %node, %c1 : i64
    scf.if %held {
      llvm.call @fs_forget(%node, %c1) : (i64, i64) -> ()
    }
    return
  }

  // Node of the '/'-separated path (len bytes; empty: the root, nodeid 1)
  // or -errno; a node other than the root holds one lookup (fs_put).
  func.func private @fs_resolve(%path: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %einval = arith.constant -22 : i64
    %slash = arith.constant 47 : i8
    %z8 = arith.constant 0 : i8
    %true = arith.constant true
    %false = arith.constant false
    %name = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %res:3 = scf.while (%pos = %c0, %node = %c1, %go = %true) : (i64, i64, i1) -> (i64, i64, i1) {
      scf.condition(%go) %pos, %node, %go : i64, i64, i1
    } do {
    ^bb0(%p0: i64, %n0: i64, %g0: i1):
      %s = scf.while (%i = %p0) : (i64) -> i64 {
        %in = arith.cmpi ult, %i, %len : i64
        %sl = scf.if %in -> (i1) {
          %bp = llvm.getelementptr %path[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %bp : !llvm.ptr -> i8
          %x = arith.cmpi eq, %b, %slash : i8
          scf.yield %x : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%sl) %i : i64
      } do {
      ^bb0(%i2: i64):
        %i3 = arith.addi %i2, %c1 : i64
        scf.yield %i3 : i64
      }
      %e = scf.while (%i = %s) : (i64) -> i64 {
        %in = arith.cmpi ult, %i, %len : i64
        %part = scf.if %in -> (i1) {
          %bp = llvm.getelementptr %path[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %bp : !llvm.ptr -> i8
          %x = arith.cmpi ne, %b, %slash : i8
          scf.yield %x : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%part) %i : i64
      } do {
      ^bb0(%i2: i64):
        %i3 = arith.addi %i2, %c1 : i64
        scf.yield %i3 : i64
      }
      %n = arith.subi %e, %s : i64
      %empty = arith.cmpi eq, %n, %c0 : i64
      %r:3 = scf.if %empty -> (i64, i64, i1) {
        scf.yield %e, %n0, %false : i64, i64, i1
      } else {
        %long = arith.cmpi ugt, %n, %c255 : i64
        %child = scf.if %long -> (i64) {
          scf.yield %einval : i64
        } else {
          %src = llvm.getelementptr %path[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %m = llvm.call @memcpy(%name, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %endp = llvm.getelementptr %name[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %z8, %endp : i8, !llvm.ptr
          %c = llvm.call @fs_lookup(%n0, %name) : (i64, !llvm.ptr) -> i64
          scf.yield %c : i64
        }
        func.call @fs_put(%n0) : (i64) -> ()
        %ok = arith.cmpi sge, %child, %c0 : i64
        scf.yield %e, %child, %ok : i64, i64, i1
      }
      scf.yield %r#0, %r#1, %r#2 : i64, i64, i1
    }
    return %res#1 : i64
  }

  // Node of argument i (a path); with i >= argc the root.
  func.func private @fs_arg_node(%ctx: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %given = arith.cmpi ult, %i, %argc : i64
    %e = llvm.mlir.addressof @s_empty : !llvm.ptr
    %p = scf.if %given -> (!llvm.ptr) {
      %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %a : !llvm.ptr
    } else {
      scf.yield %e : !llvm.ptr
    }
    %l = scf.if %given -> (i64) {
      %x = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %n = func.call @fs_resolve(%p, %l) : (!llvm.ptr, i64) -> i64
    return %n : i64
  }

  func.func private @fs_info(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %l0 = llvm.mlir.addressof @s_fs_tag : !llvm.ptr
    func.call @str(%ctx, %l0) : (!llvm.ptr, !llvm.ptr) -> ()
    %tag = llvm.call @fs_tag() : () -> !llvm.ptr
    func.call @str(%ctx, %tag) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %mw = llvm.call @fs_max_write() : () -> i64
    %l1 = llvm.mlir.addressof @s_fs_maxw : !llvm.ptr
    func.call @line(%ctx, %l1, %mw) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %rq = llvm.call @fs_stat(%c0) : (i64) -> i64
    %l2 = llvm.mlir.addressof @s_fs_req : !llvm.ptr
    func.call @line(%ctx, %l2, %rq) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %hits = llvm.call @fs_stat(%c1) : (i64) -> i64
    %l3 = llvm.mlir.addressof @s_fs_hits : !llvm.ptr
    func.call @line(%ctx, %l3, %hits) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %dh = llvm.call @fs_stat(%c5) : (i64) -> i64
    %l4 = llvm.mlir.addressof @s_fs_dhits : !llvm.ptr
    func.call @line(%ctx, %l4, %dh) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %on = llvm.call @fs_notifications() : () -> i1
    %on64 = arith.extui %on : i1 to i64
    %l5 = llvm.mlir.addressof @s_fs_notif : !llvm.ptr
    func.call @line(%ctx, %l5, %on64) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %na = llvm.call @fs_stat(%c2) : (i64) -> i64
    %l6 = llvm.mlir.addressof @s_fs_napplied : !llvm.ptr
    func.call @line(%ctx, %l6, %na) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ds = llvm.call @fs_dax_slots() : () -> i64
    %l7 = llvm.mlir.addressof @s_fs_dax : !llvm.ptr
    func.call @line(%ctx, %l7, %ds) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %dm = llvm.call @fs_stat(%c3) : (i64) -> i64
    %l8 = llvm.mlir.addressof @s_fs_maps : !llvm.ptr
    func.call @line(%ctx, %l8, %dm) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %du = llvm.call @fs_stat(%c4) : (i64) -> i64
    %l9 = llvm.mlir.addressof @s_fs_unmaps : !llvm.ptr
    func.call @line(%ctx, %l9, %du) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %db = llvm.call @fs_stat(%c6) : (i64) -> i64
    %l10 = llvm.mlir.addressof @s_fs_daxb : !llvm.ptr
    func.call @line(%ctx, %l10, %db) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  // One READDIR page: prints its entries ("<type char> <name>", without .
  // and ..); returns (offset of the last entry, entries parsed).
  func.func private @fs_ls_page(%ctx: !llvm.ptr, %buf: !llvm.ptr, %n: i64, %off: i64, %ent: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %dot = arith.constant 46 : i8
    %r:3 = scf.while (%pos = %c0, %last = %off, %k = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %go = arith.cmpi sge, %pos, %c0 : i64
      scf.condition(%go) %pos, %last, %k : i64, i64, i64
    } do {
    ^bb0(%p0: i64, %l0: i64, %k0: i64):
      %next = llvm.call @fs_dirent(%buf, %n, %p0, %ent) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %got = arith.cmpi sge, %next, %c0 : i64
      %o:2 = scf.if %got -> (i64, i64) {
        %eo = layout.load %ent, @fs_dirent_out::@off : !llvm.ptr -> i64
        %ty = layout.load %ent, @fs_dirent_out::@type : !llvm.ptr -> i64
        %nl = layout.load %ent, @fs_dirent_out::@namelen : !llvm.ptr -> i64
        %np = layout.load %ent, @fs_dirent_out::@name : !llvm.ptr -> !llvm.ptr
        %b0 = llvm.load %np : !llvm.ptr -> i8
        %d0 = arith.cmpi eq, %b0, %dot : i8
        %np1 = llvm.getelementptr %np[1] : (!llvm.ptr) -> !llvm.ptr, i8
        %b1 = llvm.load %np1 : !llvm.ptr -> i8
        %d1 = arith.cmpi eq, %b1, %dot : i8
        %is1 = arith.cmpi eq, %nl, %c1 : i64
        %is2 = arith.cmpi eq, %nl, %c2 : i64
        %self = arith.andi %is1, %d0 : i1
        %dd = arith.andi %d0, %d1 : i1
        %parent = arith.andi %is2, %dd : i1
        %skip = arith.ori %self, %parent : i1
        scf.if %skip {
        } else {
          // DT_DIR 4 'd', DT_REG 8 '-', DT_LNK 10 'l', other '?'.
          %isdir = arith.cmpi eq, %ty, %c4 : i64
          %isreg = arith.cmpi eq, %ty, %c8 : i64
          %islnk = arith.cmpi eq, %ty, %c10 : i64
          %cq = arith.constant 63 : i8
          %cl = arith.constant 108 : i8
          %cm = arith.constant 45 : i8
          %cd = arith.constant 100 : i8
          %t0 = arith.select %islnk, %cl, %cq : i8
          %t1 = arith.select %isreg, %cm, %t0 : i8
          %tc = arith.select %isdir, %cd, %t1 : i8
          func.call @chr(%ctx, %tc) : (!llvm.ptr, i8) -> ()
          func.call @sp(%ctx) : (!llvm.ptr) -> ()
          %w = llvm.call @sh_write(%ctx, %np, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        %k1 = arith.addi %k0, %c1 : i64
        scf.yield %eo, %k1 : i64, i64
      } else {
        scf.yield %l0, %k0 : i64, i64
      }
      scf.yield %next, %o#0, %o#1 : i64, i64, i64
    }
    return %r#1, %r#2 : i64, i64
  }

  func.func private @fs_ls(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4096 = arith.constant 4096 : i64
    %eio = arith.constant -5 : i64
    %true = arith.constant true
    %false = arith.constant false
    %name = llvm.mlir.addressof @n_fs : !llvm.ptr
    %node = func.call @fs_arg_node(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %node, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = func.call @fail(%ctx, %name, %node) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %fh = llvm.call @fs_opendir(%node) : (i64) -> i64
      %nofh = arith.cmpi slt, %fh, %c0 : i64
      %rr = scf.if %nofh -> (i64) {
        scf.yield %fh : i64
      } else {
        %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
        %nbz = llvm.mlir.zero : !llvm.ptr
        %nobuf = llvm.icmp "eq" %buf, %nbz : !llvm.ptr
        %nbm = arith.constant -12 : i64
        %go0 = arith.xori %nobuf, %true : i1
        %err0 = arith.select %nobuf, %nbm, %c0 : i64
        %esz = layout.size @fs_dirent_out
        %ent = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %w:3 = scf.while (%off = %c0, %err = %err0, %go = %go0) : (i64, i64, i1) -> (i64, i64, i1) {
          scf.condition(%go) %off, %err, %go : i64, i64, i1
        } do {
        ^bb0(%o0: i64, %e0: i64, %g0: i1):
          %n = llvm.call @fs_readdir(%node, %fh, %o0, %buf, %c4096) : (i64, i64, i64, !llvm.ptr, i64) -> i64
          %some = arith.cmpi sgt, %n, %c0 : i64
          %s:3 = scf.if %some -> (i64, i64, i1) {
            %pg:2 = func.call @fs_ls_page(%ctx, %buf, %n, %o0, %ent) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64)
            // A reply without one whole entry cannot advance.
            %stuck = arith.cmpi eq, %pg#1, %c0 : i64
            %e1 = arith.select %stuck, %eio, %c0 : i64
            %more = arith.xori %stuck, %true : i1
            scf.yield %pg#0, %e1, %more : i64, i64, i1
          } else {
            %neg = arith.cmpi slt, %n, %c0 : i64
            %e1 = arith.select %neg, %n, %c0 : i64
            scf.yield %o0, %e1, %false : i64, i64, i1
          }
          scf.yield %s#0, %s#1, %s#2 : i64, i64, i1
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %rel = llvm.call @fs_releasedir(%node, %fh) : (i64, i64) -> i64
        %ok = arith.cmpi eq, %w#1, %c0 : i64
        %v = arith.select %ok, %rel, %w#1 : i64
        scf.yield %v : i64
      }
      func.call @fs_put(%node) : (i64) -> ()
      %st = func.call @check(%ctx, %name, %rr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %st : i64
    }
    return %r : i64
  }

  func.func private @fs_stat_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c15 = arith.constant 15 : i64
    %c24 = arith.constant 24 : i64
    %perm = arith.constant 4095 : i64
    %name = llvm.mlir.addressof @n_fs : !llvm.ptr
    %node = func.call @fs_arg_node(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %node, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = func.call @fail(%ctx, %name, %node) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %asz = layout.size @fs_attr_result
      %attr = llvm.alloca %asz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %g = llvm.call @fs_getattr(%node, %attr) : (i64, !llvm.ptr) -> i64
      func.call @fs_put(%node) : (i64) -> ()
      %failed = arith.cmpi slt, %g, %c0 : i64
      %rr = scf.if %failed -> (i64) {
        %f = func.call @fail(%ctx, %name, %g) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %size = layout.load %attr, @fs_attr_result::@size : !llvm.ptr -> i64
        %mode = layout.load %attr, @fs_attr_result::@mode : !llvm.ptr -> i64
        %fmt0 = arith.shrui %mode, %c12 : i64
        %fmt = arith.andi %fmt0, %c15 : i64
        %types = llvm.mlir.addressof @w_ftype : !llvm.ptr
        %tn = func.call @sh_word_nth(%types, %fmt) : (!llvm.ptr, i64) -> !llvm.ptr
        %l0 = llvm.mlir.addressof @s_type : !llvm.ptr
        func.call @str(%ctx, %l0) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @str(%ctx, %tn) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
        %l1 = llvm.mlir.addressof @s_size : !llvm.ptr
        func.call @line(%ctx, %l1, %size) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %l2 = llvm.mlir.addressof @s_mode : !llvm.ptr
        func.call @str(%ctx, %l2) : (!llvm.ptr, !llvm.ptr) -> ()
        %pm = arith.andi %mode, %perm : i64
        %ob = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
        %on = llvm.call @fmt_u64(%ob, %c24, %pm, %c8) : (!llvm.ptr, i64, i64, i64) -> i64
        %w = llvm.call @sh_write(%ctx, %ob, %on) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func private @fs_cat(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4096 = arith.constant 4096 : i64
    %true = arith.constant true
    %false = arith.constant false
    %name = llvm.mlir.addressof @n_fs : !llvm.ptr
    %node = func.call @fs_arg_node(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %node, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = func.call @fail(%ctx, %name, %node) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %fh = llvm.call @fs_open(%node, %c0) : (i64, i64) -> i64
      %nofh = arith.cmpi slt, %fh, %c0 : i64
      %rr = scf.if %nofh -> (i64) {
        scf.yield %fh : i64
      } else {
        %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
        %nbz = llvm.mlir.zero : !llvm.ptr
        %nobuf = llvm.icmp "eq" %buf, %nbz : !llvm.ptr
        %nbm = arith.constant -12 : i64
        %go0 = arith.xori %nobuf, %true : i1
        %err0 = arith.select %nobuf, %nbm, %c0 : i64
        // Until end of file, an error, or the reader went away.
        %w:3 = scf.while (%off = %c0, %err = %err0, %go = %go0) : (i64, i64, i1) -> (i64, i64, i1) {
          scf.condition(%go) %off, %err, %go : i64, i64, i1
        } do {
        ^bb0(%o0: i64, %e0: i64, %g0: i1):
          %n = llvm.call @fs_read(%node, %fh, %o0, %buf, %c4096) : (i64, i64, i64, !llvm.ptr, i64) -> i64
          %some = arith.cmpi sgt, %n, %c0 : i64
          %s:3 = scf.if %some -> (i64, i64, i1) {
            %wr = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %open = arith.cmpi eq, %wr, %c0 : i64
            %o1 = arith.addi %o0, %n : i64
            scf.yield %o1, %c0, %open : i64, i64, i1
          } else {
            %neg = arith.cmpi slt, %n, %c0 : i64
            %e1 = arith.select %neg, %n, %c0 : i64
            scf.yield %o0, %e1, %false : i64, i64, i1
          }
          scf.yield %s#0, %s#1, %s#2 : i64, i64, i1
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %rel = llvm.call @fs_release(%node, %fh) : (i64, i64) -> i64
        %ok = arith.cmpi eq, %w#1, %c0 : i64
        %v = arith.select %ok, %rel, %w#1 : i64
        scf.yield %v : i64
      }
      func.call @fs_put(%node) : (i64) -> ()
      %st = func.call @check(%ctx, %name, %rr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %st : i64
    }
    return %r : i64
  }


  func.func private @fs_write_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %name = llvm.mlir.addressof @n_fs : !llvm.ptr
    %off:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %badoff = arith.cmpi ne, %off#1, %c0 : i64
    %r = scf.if %badoff -> (i64) {
      %u = llvm.mlir.addressof @sh_usage_fs : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %node = func.call @fs_arg_node(%ctx, %c2) : (!llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %node, %c0 : i64
      %rr = scf.if %bad -> (i64) {
        scf.yield %node : i64
      } else {
        // O_WRONLY
        %fh = llvm.call @fs_open(%node, %c1) : (i64, i64) -> i64
        %nofh = arith.cmpi slt, %fh, %c0 : i64
        %w = scf.if %nofh -> (i64) {
          scf.yield %fh : i64
        } else {
          %nonl = arith.constant false
          %t:2 = func.call @sh_arg_join(%ctx, %c4, %nonl) : (!llvm.ptr, i64, i1) -> (!llvm.ptr, i64)
          %jbad = arith.cmpi slt, %t#1, %c0 : i64
          %n = scf.if %jbad -> (i64) {
            scf.yield %t#1 : i64
          } else {
            %x = llvm.call @fs_write(%node, %fh, %off#0, %t#0, %t#1) : (i64, i64, i64, !llvm.ptr, i64) -> i64
            scf.yield %x : i64
          }
          llvm.call @free(%t#0) : (!llvm.ptr) -> ()
          %rel = llvm.call @fs_release(%node, %fh) : (i64, i64) -> i64
          %wok = arith.cmpi sge, %n, %c0 : i64
          %relbad = arith.cmpi slt, %rel, %c0 : i64
          %userel = arith.andi %wok, %relbad : i1
          %v = arith.select %userel, %rel, %n : i64
          scf.yield %v : i64
        }
        func.call @fs_put(%node) : (i64) -> ()
        scf.yield %w : i64
      }
      %failed = arith.cmpi slt, %rr, %c0 : i64
      %st = scf.if %failed -> (i64) {
        %f = func.call @fail(%ctx, %name, %rr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        func.call @num(%ctx, %rr) : (!llvm.ptr, i64) -> ()
        %s = llvm.mlir.addressof @s_written : !llvm.ptr
        func.call @str(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %st : i64
    }
    return %r : i64
  }

  //  fs import <path>: the file into the default object store as an
  //  imported object (store/origin.mlir obj_import): origin volume
  //  xxh64 of the export tag (1 if that is 0), origin id xxh64 of the path
  //  seeded with the volume, so importing the same path again rewrites the
  //  same object.  The first 64 KiB READ picks the asset class
  //  (store/asset.mlir: an image, audio or video signature, else a byte
  //  object), which fixes the object's chunk size; READs are written in
  //  order; one shard commit.  Prints "0x<id> <n> bytes imported".
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @obj_import(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @xxh64(!llvm.ptr, i64, i64) -> i64
  llvm.func @image_probe(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @s_imported(" bytes imported\0A\00")
  // Little-endian u32 at byte i of buf (n bytes), 0 past the end.
  func.func private @w32(%buf: !llvm.ptr, %n: i64, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %e = arith.addi %i, %c4 : i64
    %in = arith.cmpi ule, %e, %n : i64
    %r = scf.if %in -> (i64) {
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i32
      %x = arith.extui %w : i32 to i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Asset class of a file from its first n bytes: an image format
  // image_probe knows; audio: RIFF/WAVE, FLAC, AIFF, Ogg, ID3-tagged MPEG;
  // video: MPEG-TS (sync bytes at 0 and 188) or an ISO BMFF "ftyp" box;
  // else a byte object.
  func.func private @probe_class(%buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c188 = arith.constant 188 : i64
    %c189 = arith.constant 189 : i64
    %m24 = arith.constant 16777215 : i64
    %m8 = arith.constant 255 : i64
    %riff = arith.constant 1179011410 : i64
    %wave = arith.constant 1163280727 : i64
    %flac = arith.constant 1130450022 : i64
    %form = arith.constant 1297239878 : i64
    %aiff = arith.constant 1179011393 : i64
    %aifc = arith.constant 1128679745 : i64
    %ogg = arith.constant 1399285583 : i64
    %id3 = arith.constant 3359817 : i64
    %ftyp = arith.constant 1887007846 : i64
    %ts = arith.constant 71 : i64
    %img = llvm.call @image_probe(%buf, %n) : (!llvm.ptr, i64) -> i64
    %w0 = func.call @w32(%buf, %n, %c0) : (!llvm.ptr, i64, i64) -> i64
    %w4 = func.call @w32(%buf, %n, %c4) : (!llvm.ptr, i64, i64) -> i64
    %w8 = func.call @w32(%buf, %n, %c8) : (!llvm.ptr, i64, i64) -> i64
    %isriff = arith.cmpi eq, %w0, %riff : i64
    %iswave = arith.cmpi eq, %w8, %wave : i64
    %wav = arith.andi %isriff, %iswave : i1
    %fl = arith.cmpi eq, %w0, %flac : i64
    %isform = arith.cmpi eq, %w0, %form : i64
    %a1 = arith.cmpi eq, %w8, %aiff : i64
    %a2 = arith.cmpi eq, %w8, %aifc : i64
    %a12 = arith.ori %a1, %a2 : i1
    %aif = arith.andi %isform, %a12 : i1
    %og = arith.cmpi eq, %w0, %ogg : i64
    %w03 = arith.andi %w0, %m24 : i64
    %id = arith.cmpi eq, %w03, %id3 : i64
    %au0 = arith.ori %wav, %fl : i1
    %au1 = arith.ori %aif, %og : i1
    %au2 = arith.ori %au0, %au1 : i1
    %audio = arith.ori %au2, %id : i1
    %bm = arith.cmpi eq, %w4, %ftyp : i64
    %long = arith.cmpi uge, %n, %c189 : i64
    %b0 = arith.andi %w0, %m8 : i64
    %s0 = arith.cmpi eq, %b0, %ts : i64
    %w188 = func.call @w32(%buf, %n, %c188) : (!llvm.ptr, i64, i64) -> i64
    %b188 = arith.andi %w188, %m8 : i64
    %s188 = arith.cmpi eq, %b188, %ts : i64
    %ts2 = arith.andi %s0, %s188 : i1
    %mts = arith.andi %ts2, %long : i1
    %video = arith.ori %bm, %mts : i1
    %isimg = arith.cmpi ne, %img, %c0 : i64
    %ki = layout.constant @ASSET_IMAGE
    %ka = layout.constant @ASSET_AUDIO
    %kv = layout.constant @ASSET_VIDEO
    %kb = layout.constant @ASSET_BYTES
    %r0 = arith.select %video, %kv, %kb : i64
    %r1 = arith.select %audio, %ka, %r0 : i64
    %r = arith.select %isimg, %ki, %r1 : i64
    return %r : i64
  }
  func.func private @fs_import(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c56 = arith.constant 56 : i64
    %c65536 = arith.constant 65536 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %false = arith.constant false
    %name = llvm.mlir.addressof @n_fs : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nost = llvm.icmp "eq" %st, %z : !llvm.ptr
    %r = scf.if %nost -> (i64) {
      scf.yield %enodev : i64
    } else {
      %node = func.call @fs_arg_node(%ctx, %c2) : (!llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %node, %c0 : i64
      %rr = scf.if %bad -> (i64) {
        scf.yield %node : i64
      } else {
        %fh = llvm.call @fs_open(%node, %c0) : (i64, i64) -> i64
        %nofh = arith.cmpi slt, %fh, %c0 : i64
        %w = scf.if %nofh -> (i64) {
          scf.yield %fh : i64
        } else {
          %buf = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
          %nobuf = llvm.icmp "eq" %buf, %z : !llvm.ptr
          %res = scf.if %nobuf -> (i64) {
            scf.yield %enomem : i64
          } else {
            %n0 = llvm.call @fs_read(%node, %fh, %c0, %buf, %c65536) : (i64, i64, i64, !llvm.ptr, i64) -> i64
            %n0bad = arith.cmpi slt, %n0, %c0 : i64
            %x = scf.if %n0bad -> (i64) {
              scf.yield %n0 : i64
            } else {
              %class = func.call @probe_class(%buf, %n0) : (!llvm.ptr, i64) -> i64
              %tag = llvm.call @fs_tag() : () -> !llvm.ptr
              %tl = llvm.call @strlen(%tag) : (!llvm.ptr) -> i64
              %v0 = llvm.call @xxh64(%tag, %tl, %c0) : (!llvm.ptr, i64, i64) -> i64
              %vz = arith.cmpi eq, %v0, %c0 : i64
              %vol = arith.select %vz, %c1, %v0 : i64
              %path = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
              %pl = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
              %rid = llvm.call @xxh64(%path, %pl, %vol) : (!llvm.ptr, i64, i64) -> i64
              %oid = llvm.call @obj_import(%st, %vol, %rid, %class) : (!llvm.ptr, i64, i64, i64) -> i64
              %oidok = arith.cmpi sge, %oid, %c0 : i64
              // The block in buf (n bytes at off), then the next READ,
              // until end of file or an error.
              %cp:4 = scf.while (%off = %c0, %n = %n0, %err = %c0, %go = %oidok) : (i64, i64, i64, i1) -> (i64, i64, i64, i1) {
                scf.condition(%go) %off, %n, %err, %go : i64, i64, i64, i1
              } do {
              ^bb0(%o0: i64, %k0: i64, %er0: i64, %g0: i1):
                %some = arith.cmpi sgt, %k0, %c0 : i64
                %s:4 = scf.if %some -> (i64, i64, i64, i1) {
                  %wr = llvm.call @obj_write(%st, %oid, %o0, %buf, %k0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
                  %wbad = arith.cmpi slt, %wr, %c0 : i64
                  %o1 = arith.addi %o0, %k0 : i64
                  %k1 = scf.if %wbad -> (i64) {
                    scf.yield %c0 : i64
                  } else {
                    %y = llvm.call @fs_read(%node, %fh, %o1, %buf, %c65536) : (i64, i64, i64, !llvm.ptr, i64) -> i64
                    scf.yield %y : i64
                  }
                  %rbad = arith.cmpi slt, %k1, %c0 : i64
                  %e2 = arith.select %rbad, %k1, %c0 : i64
                  %e3 = arith.select %wbad, %wr, %e2 : i64
                  %more = arith.cmpi eq, %e3, %c0 : i64
                  scf.yield %o1, %k1, %e3, %more : i64, i64, i64, i1
                } else {
                  scf.yield %o0, %k0, %c0, %false : i64, i64, i64, i1
                }
                scf.yield %s#0, %s#1, %s#2, %s#3 : i64, i64, i64, i1
              }
              %e1 = arith.select %oidok, %cp#2, %oid : i64
              %cpok = arith.cmpi eq, %e1, %c0 : i64
              %y = scf.if %cpok -> (i64) {
                %shard = arith.shrui %oid, %c56 : i64
                %cm = llvm.call @store_commit(%st, %shard) : (!llvm.ptr, i64) -> i64
                %cmok = arith.cmpi eq, %cm, %c0 : i64
                scf.if %cmok {
                  func.call @hex(%ctx, %oid) : (!llvm.ptr, i64) -> ()
                  func.call @sp(%ctx) : (!llvm.ptr) -> ()
                  func.call @num(%ctx, %cp#0) : (!llvm.ptr, i64) -> ()
                  %sm = llvm.mlir.addressof @s_imported : !llvm.ptr
                  func.call @str(%ctx, %sm) : (!llvm.ptr, !llvm.ptr) -> ()
                }
                scf.yield %cm : i64
              } else {
                scf.yield %e1 : i64
              }
              scf.yield %y : i64
            }
            llvm.call @free(%buf) : (!llvm.ptr) -> ()
            scf.yield %x : i64
          }
          %rel = llvm.call @fs_release(%node, %fh) : (i64, i64) -> i64
          %relbad = arith.cmpi slt, %rel, %c0 : i64
          %resok = arith.cmpi eq, %res, %c0 : i64
          %userel = arith.andi %resok, %relbad : i1
          %v = arith.select %userel, %rel, %res : i64
          scf.yield %v : i64
        }
        func.call @fs_put(%node) : (i64) -> ()
        scf.yield %w : i64
      }
      scf.yield %rr : i64
    }
    %st2 = func.call @check(%ctx, %name, %r) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st2 : i64
  }

  func.func @sh_cmd_fs(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %name = llvm.mlir.addressof @n_fs : !llvm.ptr
    %w = llvm.mlir.addressof @w_fs : !llvm.ptr
    %a = llvm.mlir.addressof @a_fs : !llvm.ptr
    %k = func.call @sh_arg_word(%ctx, %c1, %w) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = func.call @sh_arg_shape(%ctx, %k, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r = scf.if %ok -> (i64) {
      %present = llvm.call @fs_present() : () -> i1
      %rr = scf.if %present -> (i64) {
        %ki = arith.index_cast %k : i64 to index
        %x = scf.index_switch %ki -> i64
        case 0 {
          %v = func.call @fs_info(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 1 {
          %v = func.call @fs_ls(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 2 {
          %v = func.call @fs_stat_cmd(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 3 {
          %v = func.call @fs_cat(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 4 {
          %v = func.call @fs_write_cmd(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        default {
          %v = func.call @fs_import(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        scf.yield %x : i64
      } else {
        %f = func.call @fail(%ctx, %name, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %rr : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_fs : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- p9 ---------------------------------------------------------------===//

  llvm.func @p9_present() -> i1
  llvm.func @p9_tag() -> !llvm.ptr
  llvm.func @p9_msize() -> i64
  llvm.func @p9_walk(!llvm.ptr) -> i64
  llvm.func @p9_open(i64, i64) -> i64
  llvm.func @p9_size(i64) -> i64
  llvm.func @p9_read(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @p9_clunk(i64) -> i64
  llvm.mlir.global internal constant @s_msize("msize \00")

  func.func private @p9_info(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %l0 = llvm.mlir.addressof @s_fs_tag : !llvm.ptr
    func.call @str(%ctx, %l0) : (!llvm.ptr, !llvm.ptr) -> ()
    %tag = llvm.call @p9_tag() : () -> !llvm.ptr
    func.call @str(%ctx, %tag) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %ms = llvm.call @p9_msize() : () -> i64
    %l1 = llvm.mlir.addressof @s_msize : !llvm.ptr
    func.call @line(%ctx, %l1, %ms) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  func.func private @p9_stat(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %name = llvm.mlir.addressof @n_p9 : !llvm.ptr
    %path = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %fid = llvm.call @p9_walk(%path) : (!llvm.ptr) -> i64
    %bad = arith.cmpi slt, %fid, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %fid : i64
    } else {
      %sz = llvm.call @p9_size(%fid) : (i64) -> i64
      %cl = llvm.call @p9_clunk(%fid) : (i64) -> i64
      %szok = arith.cmpi sge, %sz, %c0 : i64
      %clbad = arith.cmpi slt, %cl, %c0 : i64
      %usecl = arith.andi %szok, %clbad : i1
      %v = arith.select %usecl, %cl, %sz : i64
      scf.yield %v : i64
    }
    %failed = arith.cmpi slt, %r, %c0 : i64
    %st = scf.if %failed -> (i64) {
      %f = func.call @fail(%ctx, %name, %r) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %l = llvm.mlir.addressof @s_size : !llvm.ptr
      func.call @line(%ctx, %l, %r) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    }
    return %st : i64
  }

  func.func private @p9_cat(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4096 = arith.constant 4096 : i64
    %true = arith.constant true
    %false = arith.constant false
    %name = llvm.mlir.addressof @n_p9 : !llvm.ptr
    %path = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %fid = llvm.call @p9_walk(%path) : (!llvm.ptr) -> i64
    %bad = arith.cmpi slt, %fid, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %fid : i64
    } else {
      %o = llvm.call @p9_open(%fid, %c0) : (i64, i64) -> i64
      %opened = arith.cmpi sge, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
        %nbz = llvm.mlir.zero : !llvm.ptr
        %nobuf = llvm.icmp "eq" %buf, %nbz : !llvm.ptr
        %nbm = arith.constant -12 : i64
        %go0 = arith.xori %nobuf, %true : i1
        %err0 = arith.select %nobuf, %nbm, %c0 : i64
        %w:3 = scf.while (%off = %c0, %err = %err0, %go = %go0) : (i64, i64, i1) -> (i64, i64, i1) {
          scf.condition(%go) %off, %err, %go : i64, i64, i1
        } do {
        ^bb0(%o0: i64, %e0: i64, %g0: i1):
          %n = llvm.call @p9_read(%fid, %o0, %buf, %c4096) : (i64, i64, !llvm.ptr, i64) -> i64
          %some = arith.cmpi sgt, %n, %c0 : i64
          %s:3 = scf.if %some -> (i64, i64, i1) {
            %wr = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %open = arith.cmpi eq, %wr, %c0 : i64
            %o1 = arith.addi %o0, %n : i64
            scf.yield %o1, %c0, %open : i64, i64, i1
          } else {
            %neg = arith.cmpi slt, %n, %c0 : i64
            %e1 = arith.select %neg, %n, %c0 : i64
            scf.yield %o0, %e1, %false : i64, i64, i1
          }
          scf.yield %s#0, %s#1, %s#2 : i64, i64, i1
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %w#1 : i64
      } else {
        scf.yield %o : i64
      }
      %cl = llvm.call @p9_clunk(%fid) : (i64) -> i64
      %ok = arith.cmpi eq, %rr, %c0 : i64
      %v = arith.select %ok, %cl, %rr : i64
      scf.yield %v : i64
    }
    %st = func.call @check(%ctx, %name, %r) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st : i64
  }

  func.func @sh_cmd_p9(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %name = llvm.mlir.addressof @n_p9 : !llvm.ptr
    %w = llvm.mlir.addressof @w_p9 : !llvm.ptr
    %a = llvm.mlir.addressof @a_p9 : !llvm.ptr
    %k = func.call @sh_arg_word(%ctx, %c1, %w) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = func.call @sh_arg_shape(%ctx, %k, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r = scf.if %ok -> (i64) {
      %present = llvm.call @p9_present() : () -> i1
      %rr = scf.if %present -> (i64) {
        %ki = arith.index_cast %k : i64 to index
        %x = scf.index_switch %ki -> i64
        case 0 {
          %v = func.call @p9_info(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 1 {
          %v = func.call @p9_stat(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        default {
          %v = func.call @p9_cat(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        scf.yield %x : i64
      } else {
        %f = func.call @fail(%ctx, %name, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %rr : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_p9 : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- gpio -------------------------------------------------------------===//

  llvm.func @gpio_lines() -> i64
  llvm.func @gpio_get(i64) -> i64
  llvm.func @gpio_get_direction(i64) -> i64
  llvm.func @gpio_set(i64, i64) -> i64
  llvm.func @gpio_set_direction(i64, i64) -> i64
  llvm.func @gpio_get_names(!llvm.ptr, i64) -> i64
  llvm.func @gpio_irq_type(i64, i64) -> i64
  llvm.func @gpio_irq_arm(i64) -> i64
  llvm.func @gpio_irq_armed(i64) -> i64
  llvm.func @gpio_irq_count(i64) -> i64
  llvm.func @gpio_irq_wait(i64, i64, i64) -> i64
  llvm.func @gpio_debounce(!llvm.ptr, i64, i64) -> i64
  // Directions by value (NONE 0, OUT 1, IN 2).
  llvm.mlir.global internal constant @w_dir("none\00out\00in\00\00")
  // Triggers and their IRQ types (EDGE_RISING 1 .. LEVEL_LOW 8).
  llvm.mlir.global internal constant @w_irq("rising\00falling\00both\00high\00low\00\00")
  llvm.mlir.global internal constant @irq_types(dense<[1, 2, 3, 4, 8]> : tensor<5xi64>) : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @s_irq(" irq\00")
  llvm.mlir.global internal constant @s_settled(": settled \00")
  llvm.mlir.global internal constant @s_glitch(": glitch, back to \00")
  llvm.mlir.global internal constant @s_after(" after \00")
  llvm.mlir.global internal constant @s_samples(" samples\00")

  // Name of direction value d, "?" for an error or unknown value.
  func.func private @dir_name(%d: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %a = arith.cmpi sge, %d, %c0 : i64
    %b = arith.cmpi sle, %d, %c2 : i64
    %ok = arith.andi %a, %b : i1
    %q = llvm.mlir.addressof @s_q : !llvm.ptr
    %r = scf.if %ok -> (!llvm.ptr) {
      %l = llvm.mlir.addressof @w_dir : !llvm.ptr
      %p = func.call @sh_word_nth(%l, %d) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %q : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // "<value>" or "?" on error.
  func.func private @level(%ctx: !llvm.ptr, %v: i64) {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi slt, %v, %c0 : i64
    scf.if %bad {
      %q = llvm.mlir.addressof @s_q : !llvm.ptr
      func.call @str(%ctx, %q) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      func.call @num(%ctx, %v) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // "<line> <direction> <value>": 0 or the failure status.
  func.func private @gpio_show(%ctx: !llvm.ptr, %line: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %name = llvm.mlir.addressof @n_gpio : !llvm.ptr
    %d = llvm.call @gpio_get_direction(%line) : (i64) -> i64
    %v = llvm.call @gpio_get(%line) : (i64) -> i64
    %dbad = arith.cmpi slt, %d, %c0 : i64
    %err = arith.select %dbad, %d, %v : i64
    %bad = arith.cmpi slt, %err, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = func.call @fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      func.call @num(%ctx, %line) : (!llvm.ptr, i64) -> ()
      func.call @sp(%ctx) : (!llvm.ptr) -> ()
      %dn = func.call @dir_name(%d) : (i64) -> !llvm.ptr
      func.call @str(%ctx, %dn) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @sp(%ctx) : (!llvm.ptr) -> ()
      func.call @num(%ctx, %v) : (!llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Every line: number, name ("-" when unnamed), direction, value and
  // " irq" while its interrupt buffer is posted.
  func.func private @gpio_ls(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %cap = arith.constant 65536 : i64
    %name = llvm.mlir.addressof @n_gpio : !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %sz_z = llvm.mlir.zero : !llvm.ptr
    %sz_oom = llvm.icmp "eq" %buf, %sz_z : !llvm.ptr
    %sz = scf.if %sz_oom -> (i64) {
      %sz_e = arith.constant -12 : i64
      scf.yield %sz_e : i64
    } else {
      %sz_v = llvm.call @gpio_get_names(%buf, %cap) : (!llvm.ptr, i64) -> i64
      scf.yield %sz_v : i64
    }
    %bad = arith.cmpi slt, %sz, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = func.call @fail(%ctx, %name, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %n = llvm.call @gpio_lines() : () -> i64
      %dash = llvm.mlir.addressof @s_dash : !llvm.ptr
      // pos: offset of line i's name in the names block (>= sz: unnamed).
      %end = scf.for %i = %c0 to %n step %c1 iter_args(%pos = %c0) -> (i64) : i64 {
        %inside = arith.cmpi ult, %pos, %sz : i64
        %np = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %nl0 = scf.if %inside -> (i64) {
          %x = llvm.call @strlen(%np) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %named = arith.cmpi ne, %nl0, %c0 : i64
        %shown = arith.select %named, %np, %dash : !llvm.ptr
        func.call @pad(%ctx, %i, %c3) : (!llvm.ptr, i64, i64) -> ()
        func.call @sp(%ctx) : (!llvm.ptr) -> ()
        %w = llvm.call @sh_puts_pad(%ctx, %shown, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        func.call @sp(%ctx) : (!llvm.ptr) -> ()
        %d = llvm.call @gpio_get_direction(%i) : (i64) -> i64
        %dn = func.call @dir_name(%d) : (i64) -> !llvm.ptr
        %w2 = llvm.call @sh_puts_pad(%ctx, %dn, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        func.call @sp(%ctx) : (!llvm.ptr) -> ()
        %v = llvm.call @gpio_get(%i) : (i64) -> i64
        func.call @level(%ctx, %v) : (!llvm.ptr, i64) -> ()
        %armed = llvm.call @gpio_irq_armed(%i) : (i64) -> i64
        %on = arith.cmpi ne, %armed, %c0 : i64
        scf.if %on {
          %s = llvm.mlir.addressof @s_irq : !llvm.ptr
          func.call @str(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
        %adv = arith.addi %nl0, %c1 : i64
        %next = arith.addi %pos, %adv : i64
        scf.yield %next : i64
      }
      scf.yield %c0 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Debounces the line after an event: samples every 1 ms until the
  // event's level `want` held for `stable` samples (1), the level before
  // it did (2), or the deadline passed (-ETIMEDOUT) / a read failed.
  // Returns (outcome, samples).
  func.func private @gpio_settle(%line: i64, %want: i64, %stable: i64, %deadline: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ms = arith.constant 1000000 : i64
    %etimedout = arith.constant -110 : i64
    %sz = layout.size @gpio_debounce_state
    %st = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %old = arith.xori %want, %c1 : i64
    %old32 = arith.trunci %old : i64 to i32
    %z32 = arith.constant 0 : i32
    layout.store %old, %st, @gpio_debounce_state::@output : i64, !llvm.ptr
    layout.store %old32, %st, @gpio_debounce_state::@candidate : i32, !llvm.ptr
    layout.store %z32, %st, @gpio_debounce_state::@run : i32, !llvm.ptr
    %r:2 = scf.while (%res = %c0, %k = %c0) : (i64, i64) -> (i64, i64) {
      %pending = arith.cmpi eq, %res, %c0 : i64
      scf.condition(%pending) %res, %k : i64, i64
    } do {
    ^bb0(%r0: i64, %k0: i64):
      %s = llvm.call @gpio_get(%line) : (i64) -> i64
      %k1 = arith.addi %k0, %c1 : i64
      %bad = arith.cmpi slt, %s, %c0 : i64
      %out = scf.if %bad -> (i64) {
        scf.yield %s : i64
      } else {
        %ch = llvm.call @gpio_debounce(%st, %s, %stable) : (!llvm.ptr, i64, i64) -> i64
        %run32 = layout.load %st, @gpio_debounce_state::@run : !llvm.ptr -> i32
        %run = arith.extui %run32 : i32 to i64
        %settled = arith.cmpi ne, %ch, %c0 : i64
        %isold = arith.cmpi eq, %s, %old : i64
        %long = arith.cmpi uge, %run, %stable : i64
        %glitch = arith.andi %isold, %long : i1
        %g = arith.select %glitch, %c2, %c0 : i64
        %v = arith.select %settled, %c1, %g : i64
        %open = arith.cmpi eq, %v, %c0 : i64
        %v2 = scf.if %open -> (i64) {
          %now = llvm.call @monotonic_ns() : () -> i64
          %late = arith.cmpi sgt, %now, %deadline : i64
          scf.if %late {
          } else {
            %x = llvm.call @sleep_ns(%ms) : (i64) -> i1
          }
          %t = arith.select %late, %etimedout, %c0 : i64
          scf.yield %t : i64
        } else {
          scf.yield %v : i64
        }
        scf.yield %v2 : i64
      }
      scf.yield %out, %k1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func private @gpio_wait(%ctx: !llvm.ptr, %line: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %ms = arith.constant 1000000 : i64
    %dflt = arith.constant 10000 : i64
    %ebusy = arith.constant -16 : i64
    %name = llvm.mlir.addressof @n_gpio : !llvm.ptr
    %wl = llvm.mlir.addressof @w_irq : !llvm.ptr
    %ti = func.call @sh_arg_word(%ctx, %c3, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %hast = arith.cmpi ugt, %argc, %c4 : i64
    %hass = arith.cmpi ugt, %argc, %c5 : i64
    %t:2 = scf.if %hast -> (i64, i64) {
      %x:2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %x#1, %x#0 : i64, i64
    } else {
      scf.yield %c0, %dflt : i64, i64
    }
    %s:2 = scf.if %hass -> (i64, i64) {
      %x:2 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %x#1, %x#0 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %known = arith.cmpi sge, %ti, %c0 : i64
    %perr = arith.ori %t#0, %s#0 : i64
    %parsed = arith.cmpi eq, %perr, %c0 : i64
    %maxms = arith.constant 3600000 : i64
    %tok = arith.cmpi ule, %t#1, %maxms : i64
    %stok = arith.cmpi ule, %s#1, %maxms : i64
    %a0 = arith.andi %known, %parsed : i1
    %a1 = arith.andi %tok, %stok : i1
    %valid = arith.andi %a0, %a1 : i1
    %r = scf.if %valid -> (i64) {
      %tg = llvm.mlir.addressof @irq_types : !llvm.ptr
      %tp = llvm.getelementptr %tg[%ti] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %type = llvm.load %tp : !llvm.ptr -> i64
      // Level of the event: high for rising / high, low for falling / low,
      // for both the opposite of the level now.
      %rise = arith.cmpi eq, %type, %c1 : i64
      %high = arith.cmpi eq, %type, %c4 : i64
      %up = arith.ori %rise, %high : i1
      %isboth = arith.cmpi eq, %type, %c3 : i64
      %now = llvm.call @gpio_get(%line) : (i64) -> i64
      %flip = arith.xori %now, %c1 : i64
      %fixed = arith.extui %up : i1 to i64
      %want = arith.select %isboth, %flip, %fixed : i64
      %e0 = arith.cmpi slt, %now, %c0 : i64
      %rr = scf.if %e0 -> (i64) {
        scf.yield %now : i64
      } else {
        %it = llvm.call @gpio_irq_type(%line, %type) : (i64, i64) -> i64
        %itbad = arith.cmpi slt, %it, %c0 : i64
        %x = scf.if %itbad -> (i64) {
          scf.yield %it : i64
        } else {
          %base = llvm.call @gpio_irq_count(%line) : (i64) -> i64
          %arm = llvm.call @gpio_irq_arm(%line) : (i64) -> i64
          %busy = arith.cmpi eq, %arm, %ebusy : i64
          %armok0 = arith.cmpi eq, %arm, %c0 : i64
          %armok = arith.ori %armok0, %busy : i1
          %tns = arith.muli %t#1, %ms : i64
          %t0 = llvm.call @monotonic_ns() : () -> i64
          %deadline = arith.addi %t0, %tns : i64
          %y = scf.if %armok -> (i64) {
            %target = arith.addi %base, %c1 : i64
            %fired = llvm.call @gpio_irq_wait(%line, %target, %tns) : (i64, i64, i64) -> i64
            %fbad = arith.cmpi slt, %fired, %c0 : i64
            %z = scf.if %fbad -> (i64) {
              scf.yield %fired : i64
            } else {
              func.call @num(%ctx, %line) : (!llvm.ptr, i64) -> ()
              func.call @sp(%ctx) : (!llvm.ptr) -> ()
              %tn = func.call @sh_word_nth(%wl, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
              func.call @str(%ctx, %tn) : (!llvm.ptr, !llvm.ptr) -> ()
              %deb = arith.cmpi ne, %s#1, %c0 : i64
              %d = scf.if %deb -> (i64) {
                %o:2 = func.call @gpio_settle(%line, %want, %s#1, %deadline) : (i64, i64, i64, i64) -> (i64, i64)
                %ok1 = arith.cmpi eq, %o#0, %c1 : i64
                %ok2 = arith.cmpi eq, %o#0, %c2 : i64
                scf.if %ok1 {
                  %l = llvm.mlir.addressof @s_settled : !llvm.ptr
                  func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
                  func.call @num(%ctx, %want) : (!llvm.ptr, i64) -> ()
                }
                scf.if %ok2 {
                  %l = llvm.mlir.addressof @s_glitch : !llvm.ptr
                  func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
                  %old = arith.xori %want, %c1 : i64
                  func.call @num(%ctx, %old) : (!llvm.ptr, i64) -> ()
                }
                %done = arith.ori %ok1, %ok2 : i1
                scf.if %done {
                  %la = llvm.mlir.addressof @s_after : !llvm.ptr
                  func.call @str(%ctx, %la) : (!llvm.ptr, !llvm.ptr) -> ()
                  func.call @num(%ctx, %o#1) : (!llvm.ptr, i64) -> ()
                  %ls = llvm.mlir.addressof @s_samples : !llvm.ptr
                  func.call @str(%ctx, %ls) : (!llvm.ptr, !llvm.ptr) -> ()
                }
                %e = arith.select %done, %c0, %o#0 : i64
                scf.yield %e : i64
              } else {
                scf.yield %c0 : i64
              }
              func.call @nl(%ctx) : (!llvm.ptr) -> ()
              scf.yield %d : i64
            }
            scf.yield %z : i64
          } else {
            scf.yield %arm : i64
          }
          // Trigger off again (returns the posted buffer).
          %off = llvm.call @gpio_irq_type(%line, %c0) : (i64, i64) -> i64
          %clean = arith.cmpi eq, %y, %c0 : i64
          %v = arith.select %clean, %off, %y : i64
          scf.yield %v : i64
        }
        scf.yield %x : i64
      }
      %st = func.call @check(%ctx, %name, %rr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %st : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_gpio : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_gpio(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enodev = arith.constant -19 : i64
    %name = llvm.mlir.addressof @n_gpio : !llvm.ptr
    %w = llvm.mlir.addressof @w_gpio : !llvm.ptr
    %a = llvm.mlir.addressof @a_gpio : !llvm.ptr
    %u = llvm.mlir.addressof @sh_usage_gpio : !llvm.ptr
    %k = func.call @sh_arg_word(%ctx, %c1, %w) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %shaped = func.call @sh_arg_shape(%ctx, %k, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    // Every subcommand but ls names a line first.
    %isls = arith.cmpi eq, %k, %c0 : i64
    %ln:2 = scf.if %isls -> (i64, i64) {
      scf.yield %c0, %c0 : i64, i64
    } else {
      %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
      %has = arith.cmpi ugt, %argc, %c2 : i64
      %x:2 = scf.if %has -> (i64, i64) {
        %y:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
        scf.yield %y#1, %y#0 : i64, i64
      } else {
        %einval = arith.constant -22 : i64
        scf.yield %einval, %c0 : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    }
    %lineok = arith.cmpi eq, %ln#0, %c0 : i64
    %ok = arith.andi %shaped, %lineok : i1
    %r = scf.if %ok -> (i64) {
      %n = llvm.call @gpio_lines() : () -> i64
      %present = arith.cmpi ne, %n, %c0 : i64
      %rr = scf.if %present -> (i64) {
        %ki = arith.index_cast %k : i64 to index
        %x = scf.index_switch %ki -> i64
        case 0 {
          %v = func.call @gpio_ls(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 1 {
          %v = func.call @gpio_show(%ctx, %ln#1) : (!llvm.ptr, i64) -> i64
          scf.yield %v : i64
        }
        case 2 {
          %val:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
          %vok = arith.cmpi eq, %val#1, %c0 : i64
          %v = scf.if %vok -> (i64) {
            %s = llvm.call @gpio_set(%ln#1, %val#0) : (i64, i64) -> i64
            %sok = arith.cmpi eq, %s, %c0 : i64
            %d = scf.if %sok -> (i64) {
              %e = llvm.call @gpio_set_direction(%ln#1, %c1) : (i64, i64) -> i64
              scf.yield %e : i64
            } else {
              scf.yield %s : i64
            }
            %dok = arith.cmpi eq, %d, %c0 : i64
            %res = scf.if %dok -> (i64) {
              %y = func.call @gpio_show(%ctx, %ln#1) : (!llvm.ptr, i64) -> i64
              scf.yield %y : i64
            } else {
              %y = func.call @fail(%ctx, %name, %d) : (!llvm.ptr, !llvm.ptr, i64) -> i64
              scf.yield %y : i64
            }
            scf.yield %res : i64
          } else {
            %y = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
            scf.yield %y : i64
          }
          scf.yield %v : i64
        }
        case 3 {
          %dl = llvm.mlir.addressof @w_dir : !llvm.ptr
          %dir = func.call @sh_arg_word(%ctx, %c3, %dl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %known = arith.cmpi sge, %dir, %c0 : i64
          %v = scf.if %known -> (i64) {
            %e = llvm.call @gpio_set_direction(%ln#1, %dir) : (i64, i64) -> i64
            %eok = arith.cmpi eq, %e, %c0 : i64
            %res = scf.if %eok -> (i64) {
              %y = func.call @gpio_show(%ctx, %ln#1) : (!llvm.ptr, i64) -> i64
              scf.yield %y : i64
            } else {
              %y = func.call @fail(%ctx, %name, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
              scf.yield %y : i64
            }
            scf.yield %res : i64
          } else {
            %y = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
            scf.yield %y : i64
          }
          scf.yield %v : i64
        }
        default {
          %v = func.call @gpio_wait(%ctx, %ln#1) : (!llvm.ptr, i64) -> i64
          scf.yield %v : i64
        }
        scf.yield %x : i64
      } else {
        %f = func.call @fail(%ctx, %name, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %rr : i64
    } else {
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- i2c --------------------------------------------------------------===//

  llvm.func @i2c_present() -> i1
  llvm.func @i2c_msg(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @i2c_transfer(!llvm.ptr, i64) -> i64

  // SMBus Quick to every 7-bit address but the reserved 0x00-0x07 and
  // 0x78-0x7f; prints the ones that acknowledge.
  func.func private @i2c_scan(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c120 = arith.constant 120 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @n_i2c : !llvm.ptr
    %msz = layout.size @i2c_msg
    %m = llvm.alloca %msz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // A NACK (-EIO) is an absent target; any other error ends the scan.
    %err = scf.for %a = %c8 to %c120 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %clean = arith.cmpi eq, %e, %c0 : i64
      %e2 = scf.if %clean -> (i64) {
        %l = llvm.call @i2c_msg(%m, %a, %c0, %c0, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %r = llvm.call @i2c_transfer(%m, %c1) : (!llvm.ptr, i64) -> i64
        %ack = arith.cmpi eq, %r, %c1 : i64
        scf.if %ack {
          func.call @hex(%ctx, %a) : (!llvm.ptr, i64) -> ()
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        %nack = arith.cmpi eq, %r, %eio : i64
        %neg = arith.cmpi slt, %r, %c0 : i64
        %nn = arith.constant true
        %notnack = arith.xori %nack, %nn : i1
        %hard = arith.andi %neg, %notnack : i1
        %x = arith.select %hard, %r, %c0 : i64
        scf.yield %x : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %e2 : i64
    }
    %st = func.call @check(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st : i64
  }

  func.func private @i2c_read(%ctx: !llvm.ptr, %addr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c256 = arith.constant 256 : i64
    %true = arith.constant true
    %name = llvm.mlir.addressof @n_i2c : !llvm.ptr
    %n:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %hasreg = arith.cmpi ugt, %argc, %c4 : i64
    %reg:2 = scf.if %hasreg -> (i64, i64) {
      %x:2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %x#1, %x#0 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %perr = arith.ori %n#1, %reg#0 : i64
    %parsed = arith.cmpi eq, %perr, %c0 : i64
    %nz = arith.cmpi ne, %n#0, %c0 : i64
    %nle = arith.cmpi ule, %n#0, %c256 : i64
    %c255 = arith.constant 255 : i64
    %rle = arith.cmpi ule, %reg#1, %c255 : i64
    %v0 = arith.andi %parsed, %nz : i1
    %v1 = arith.andi %nle, %rle : i1
    %valid = arith.andi %v0, %v1 : i1
    %r = scf.if %valid -> (i64) {
      %msz = layout.size @i2c_msg
      %c2 = arith.constant 2 : i64
      %msb = arith.muli %msz, %c2 : i64
      %msgs = llvm.alloca %msb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %regb = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
      %r8 = arith.trunci %reg#1 : i64 to i8
      llvm.store %r8, %regb : i8, !llvm.ptr
      %buf = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
      // {write reg,} read n: one group.
      %rd = scf.if %hasreg -> (!llvm.ptr) {
        %l = llvm.call @i2c_msg(%msgs, %addr, %c0, %c1, %regb) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %m1 = llvm.getelementptr %msgs[%msz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.yield %m1 : !llvm.ptr
      } else {
        scf.yield %msgs : !llvm.ptr
      }
      %l2 = llvm.call @i2c_msg(%rd, %addr, %c1, %n#0, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %count = arith.select %hasreg, %c2, %c1 : i64
      %t = llvm.call @i2c_transfer(%msgs, %count) : (!llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %t, %c0 : i64
      %x = scf.if %bad -> (i64) {
        %f = func.call @fail(%ctx, %name, %t) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        func.call @hexdump(%ctx, %buf, %n#0, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_i2c : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @i2c_write(%ctx: !llvm.ptr, %addr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %name = llvm.mlir.addressof @n_i2c : !llvm.ptr
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %n = func.call @argbytes(%ctx, %c3, %buf, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %n, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %u = llvm.mlir.addressof @sh_usage_i2c : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %msz = layout.size @i2c_msg
      %m = llvm.alloca %msz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %l = llvm.call @i2c_msg(%m, %addr, %c0, %n, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %t = llvm.call @i2c_transfer(%m, %c1) : (!llvm.ptr, i64) -> i64
      %tbad = arith.cmpi slt, %t, %c0 : i64
      %x = scf.if %tbad -> (i64) {
        %f = func.call @fail(%ctx, %name, %t) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        func.call @num(%ctx, %n) : (!llvm.ptr, i64) -> ()
        %s = llvm.mlir.addressof @s_written : !llvm.ptr
        func.call @str(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_i2c(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enodev = arith.constant -19 : i64
    %name = llvm.mlir.addressof @n_i2c : !llvm.ptr
    %w = llvm.mlir.addressof @w_i2c : !llvm.ptr
    %a = llvm.mlir.addressof @a_i2c : !llvm.ptr
    %u = llvm.mlir.addressof @sh_usage_i2c : !llvm.ptr
    %k = func.call @sh_arg_word(%ctx, %c1, %w) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %shaped = func.call @sh_arg_shape(%ctx, %k, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    // read and write name a 7-bit address first.
    %isscan = arith.cmpi eq, %k, %c0 : i64
    %ad:2 = scf.if %shaped -> (i64, i64) {
      %x:2 = scf.if %isscan -> (i64, i64) {
        scf.yield %c0, %c0 : i64, i64
      } else {
        %y:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
        scf.yield %y#1, %y#0 : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      %einval = arith.constant -22 : i64
      scf.yield %einval, %c0 : i64, i64
    }
    %c127 = arith.constant 127 : i64
    %addrok = arith.cmpi ule, %ad#1, %c127 : i64
    %parsed = arith.cmpi eq, %ad#0, %c0 : i64
    %ok0 = arith.andi %shaped, %parsed : i1
    %ok = arith.andi %ok0, %addrok : i1
    %r = scf.if %ok -> (i64) {
      %present = llvm.call @i2c_present() : () -> i1
      %rr = scf.if %present -> (i64) {
        %ki = arith.index_cast %k : i64 to index
        %x = scf.index_switch %ki -> i64
        case 0 {
          %v = func.call @i2c_scan(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 1 {
          %v = func.call @i2c_read(%ctx, %ad#1) : (!llvm.ptr, i64) -> i64
          scf.yield %v : i64
        }
        default {
          %v = func.call @i2c_write(%ctx, %ad#1) : (!llvm.ptr, i64) -> i64
          scf.yield %v : i64
        }
        scf.yield %x : i64
      } else {
        %f = func.call @fail(%ctx, %name, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %rr : i64
    } else {
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- spi --------------------------------------------------------------===//

  llvm.func @spi_config() -> !llvm.ptr
  llvm.func @spi_head(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @spi_head_check(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @spi_transfer(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @s_m("-m\00")
  llvm.mlir.global internal constant @s_f("-f\00")
  llvm.mlir.global internal constant @s_spi_cs("chip_selects \00")
  llvm.mlir.global internal constant @s_spi_csch("cs_change \00")
  llvm.mlir.global internal constant @s_spi_tx("tx_nbits \00")
  llvm.mlir.global internal constant @s_spi_rx("rx_nbits \00")
  llvm.mlir.global internal constant @s_spi_bpw("bits_per_word_mask \00")
  llvm.mlir.global internal constant @s_spi_mode("mode_func \00")
  llvm.mlir.global internal constant @s_spi_freq("max_freq_hz \00")

  // Label, value in hex, newline.
  func.func private @hexline(%ctx: !llvm.ptr, %label: !llvm.ptr, %v: i64) {
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %v) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  func.func private @spi_info(%ctx: !llvm.ptr, %cfg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %cs8 = layout.load %cfg, @virtio_spi_config::@cs_max_number : !llvm.ptr -> i8
    %cs = arith.extui %cs8 : i8 to i64
    %l0 = llvm.mlir.addressof @s_spi_cs : !llvm.ptr
    func.call @line(%ctx, %l0, %cs) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ch8 = layout.load %cfg, @virtio_spi_config::@cs_change_supported : !llvm.ptr -> i8
    %ch = arith.extui %ch8 : i8 to i64
    %l1 = llvm.mlir.addressof @s_spi_csch : !llvm.ptr
    func.call @line(%ctx, %l1, %ch) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tx8 = layout.load %cfg, @virtio_spi_config::@tx_nbits_supported : !llvm.ptr -> i8
    %tx = arith.extui %tx8 : i8 to i64
    %l2 = llvm.mlir.addressof @s_spi_tx : !llvm.ptr
    func.call @hexline(%ctx, %l2, %tx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %rx8 = layout.load %cfg, @virtio_spi_config::@rx_nbits_supported : !llvm.ptr -> i8
    %rx = arith.extui %rx8 : i8 to i64
    %l3 = llvm.mlir.addressof @s_spi_rx : !llvm.ptr
    func.call @hexline(%ctx, %l3, %rx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %bpw32 = layout.load %cfg, @virtio_spi_config::@bits_per_word_mask : !llvm.ptr -> i32
    %bpw = arith.extui %bpw32 : i32 to i64
    %l4 = llvm.mlir.addressof @s_spi_bpw : !llvm.ptr
    func.call @hexline(%ctx, %l4, %bpw) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %mf32 = layout.load %cfg, @virtio_spi_config::@mode_func_supported : !llvm.ptr -> i32
    %mf = arith.extui %mf32 : i32 to i64
    %l5 = llvm.mlir.addressof @s_spi_mode : !llvm.ptr
    func.call @hexline(%ctx, %l5, %mf) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %fq32 = layout.load %cfg, @virtio_spi_config::@max_freq_hz : !llvm.ptr -> i32
    %fq = arith.extui %fq32 : i32 to i64
    %l6 = llvm.mlir.addressof @s_spi_freq : !llvm.ptr
    func.call @line(%ctx, %l6, %fq) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  // xfer [-m mode] [-f hz] <cs> <byte>...
  func.func private @spi_xfer(%ctx: !llvm.ptr, %cfg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %u32 = arith.constant 4294967295 : i64
    %mhz = arith.constant 1000000 : i64
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %name = llvm.mlir.addressof @n_spi : !llvm.ptr
    %sm = llvm.mlir.addressof @s_m : !llvm.ptr
    %sf = llvm.mlir.addressof @s_f : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    // Options: (next argument, mode, freq, parse error).
    %o:4 = scf.while (%i = %c2, %mode = %c0, %freq = %mhz, %e = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %ism = llvm.call @sh_arg_is(%ctx, %i, %sm) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %isf = llvm.call @sh_arg_is(%ctx, %i, %sf) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %opt = arith.ori %ism, %isf : i1
      %clean = arith.cmpi eq, %e, %c0 : i64
      %go = arith.andi %opt, %clean : i1
      scf.condition(%go) %i, %mode, %freq, %e : i64, i64, i64, i64
    } do {
    ^bb0(%i0: i64, %m0: i64, %f0: i64, %e0: i64):
      %ism = llvm.call @sh_arg_is(%ctx, %i0, %sm) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %vi = arith.addi %i0, %c1 : i64
      %has = arith.cmpi ult, %vi, %argc : i64
      %v:2 = scf.if %has -> (i64, i64) {
        %x:2 = func.call @sh_arg_u64(%ctx, %vi) : (!llvm.ptr, i64) -> (i64, i64)
        scf.yield %x#1, %x#0 : i64, i64
      } else {
        scf.yield %einval, %c0 : i64, i64
      }
      %wide = arith.cmpi ugt, %v#1, %u32 : i64
      %e1 = arith.select %wide, %einval, %v#0 : i64
      %m1 = arith.select %ism, %v#1, %m0 : i64
      %f1 = arith.select %ism, %f0, %v#1 : i64
      %next = arith.addi %i0, %c2 : i64
      scf.yield %next, %m1, %f1, %e1 : i64, i64, i64, i64
    }
    %first = arith.addi %o#0, %c1 : i64
    %enough = arith.cmpi ult, %first, %argc : i64
    %optok = arith.cmpi eq, %o#3, %c0 : i64
    %shapeok = arith.andi %enough, %optok : i1
    %cs:2 = scf.if %shapeok -> (i64, i64) {
      %x:2 = func.call @sh_arg_u64(%ctx, %o#0) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %x#1, %x#0 : i64, i64
    } else {
      scf.yield %einval, %c0 : i64, i64
    }
    %csok0 = arith.cmpi eq, %cs#0, %c0 : i64
    %csok1 = arith.cmpi ule, %cs#1, %c255 : i64
    %csok = arith.andi %csok0, %csok1 : i1
    %tx = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %n = scf.if %csok -> (i64) {
      %x = func.call @argbytes(%ctx, %first, %tx, %c256) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    %nok = arith.cmpi sgt, %n, %c0 : i64
    %r = scf.if %nok -> (i64) {
      %hsz = layout.size @spi_transfer_head
      %head = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %l = llvm.call @spi_head(%head, %cs#1, %c8, %o#1, %o#2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %chk = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
      %chkok = arith.cmpi eq, %chk, %c0 : i64
      %x = scf.if %chkok -> (i64) {
        %rx = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
        %t = llvm.call @spi_transfer(%head, %tx, %rx, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        %tok = arith.cmpi eq, %t, %c0 : i64
        %y = scf.if %tok -> (i64) {
          func.call @hexdump(%ctx, %rx, %n, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
          scf.yield %c0 : i64
        } else {
          %f = func.call @fail(%ctx, %name, %t) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        scf.yield %y : i64
      } else {
        %f = func.call @fail(%ctx, %name, %chk) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %x : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_spi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_spi(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %name = llvm.mlir.addressof @n_spi : !llvm.ptr
    %w = llvm.mlir.addressof @w_spi : !llvm.ptr
    %a = llvm.mlir.addressof @a_spi : !llvm.ptr
    %k = func.call @sh_arg_word(%ctx, %c1, %w) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = func.call @sh_arg_shape(%ctx, %k, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r = scf.if %ok -> (i64) {
      %cfg = llvm.call @spi_config() : () -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %present = llvm.icmp "ne" %cfg, %null : !llvm.ptr
      %rr = scf.if %present -> (i64) {
        %info = arith.cmpi eq, %k, %c0 : i64
        %x = scf.if %info -> (i64) {
          %v = func.call @spi_info(%ctx, %cfg) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %v : i64
        } else {
          %v = func.call @spi_xfer(%ctx, %cfg) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %v : i64
        }
        scf.yield %x : i64
      } else {
        %f = func.call @fail(%ctx, %name, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %rr : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_spi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- scmi -------------------------------------------------------------===//

  llvm.func @scmi_present() -> i1
  llvm.func @scmi_vendor(i64, !llvm.ptr) -> i64
  llvm.func @scmi_protocol_version(i64) -> i64
  llvm.func @scmi_protocols(!llvm.ptr, i64) -> i64
  llvm.func @scmi_message_supported(i64, i64) -> i64
  llvm.func @scmi_power_state_set(i64, i64, i64) -> i64
  llvm.func @scmi_power_state_get(i64) -> i64
  llvm.func @scmi_power_notify(i64, i64) -> i64
  llvm.func @scmi_sensor_list(!llvm.ptr, i64) -> i64
  llvm.func @scmi_sensor_read(i64, !llvm.ptr) -> i64
  llvm.func @scmi_sensor_config_set(i64, i64) -> i64
  llvm.func @scmi_sensor_trip_notify(i64, i64) -> i64
  llvm.func @scmi_sensor_trip_config(i64, i64, i64, i64) -> i64
  llvm.func @scmi_event_wait(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.mlir.global internal constant @s_vendor("vendor \00")
  // Notify command of protocols 0x10..0x19 (0: none).
  llvm.mlir.global internal constant @scmi_notify_msg(dense<[0, 6, 5, 9, 9, 4, 5, 0, 10, 0]> : tensor<10xi64>) : !llvm.array<10 x i64>
  llvm.mlir.global internal constant @s_subvendor("sub_vendor \00")
  llvm.mlir.global internal constant @s_base("base \00")
  llvm.mlir.global internal constant @s_protocol("protocol \00")
  llvm.mlir.global internal constant @s_notif(" notifications \00")
  llvm.mlir.global internal constant @w_yesno("no\00yes\00\00")
  llvm.mlir.global internal constant @s_lost("events_lost \00")
  llvm.mlir.global internal constant @s_sensor("sensor \00")
  llvm.mlir.global internal constant @s_trip(" trip point \00")
  llvm.mlir.global internal constant @s_domain("domain \00")
  llvm.mlir.global internal constant @s_pdomain("power domain \00")
  llvm.mlir.global internal constant @s_notify("notify\00")
  llvm.mlir.global internal constant @s_notifs(" notifications \00")
  llvm.mlir.global internal constant @s_state_on("on\00")
  llvm.mlir.global internal constant @s_state_off("off\00")
  llvm.mlir.global internal constant @s_up(" up\00")
  llvm.mlir.global internal constant @s_down(" down\00")
  llvm.mlir.global internal constant @s_message(" message \00")
  llvm.mlir.global internal constant @s_bytes(" bytes\00")
  llvm.mlir.global internal constant @w_trip("off\00rising\00falling\00both\00\00")
  llvm.mlir.global internal constant @s_unit("unit \00")
  llvm.mlir.global internal constant @s_error("error \00")
  // Sensor types 0..20 (DEN0056E §4.7.2.5.1, the unit of each reading).
  llvm.mlir.global internal constant @w_units("none\00unspecified\00C\00F\00K\00V\00A\00W\00J\00coulomb\00VA\00nit\00lm\00lx\00cd\00kPa\00psi\00N\00cfm\00rpm\00Hz\00\00")

  // major.minor of an SCMI version word (major << 16 | minor).
  func.func private @version(%ctx: !llvm.ptr, %v: i64) {
    %c16 = arith.constant 16 : i64
    %m = arith.constant 65535 : i64
    %dot = arith.constant 46 : i8
    %maj = arith.shrui %v, %c16 : i64
    %min = arith.andi %v, %m : i64
    func.call @num(%ctx, %maj) : (!llvm.ptr, i64) -> ()
    func.call @chr(%ctx, %dot) : (!llvm.ptr, i8) -> ()
    func.call @num(%ctx, %min) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @scmi_info(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c21 = arith.constant 21 : i64
    %c256 = arith.constant 256 : i64
    %eopnotsupp = arith.constant -95 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %v = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %r0 = llvm.call @scmi_vendor(%c0, %v) : (i64, !llvm.ptr) -> i64
    %bad0 = arith.cmpi slt, %r0, %c0 : i64
    %r = scf.if %bad0 -> (i64) {
      %f = func.call @fail(%ctx, %name, %r0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %l0 = llvm.mlir.addressof @s_vendor : !llvm.ptr
      func.call @str(%ctx, %l0) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @str(%ctx, %v) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      // BASE_DISCOVER_SUB_VENDOR is optional.
      %r1 = llvm.call @scmi_vendor(%c1, %v) : (i64, !llvm.ptr) -> i64
      %has1 = arith.cmpi eq, %r1, %c0 : i64
      scf.if %has1 {
        %l1 = llvm.mlir.addressof @s_subvendor : !llvm.ptr
        func.call @str(%ctx, %l1) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @str(%ctx, %v) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      %unsup = arith.cmpi eq, %r1, %eopnotsupp : i64
      %ok1 = arith.ori %has1, %unsup : i1
      %bv = llvm.call @scmi_protocol_version(%c16) : (i64) -> i64
      %ids = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
      %n = llvm.call @scmi_protocols(%ids, %c256) : (!llvm.ptr, i64) -> i64
      %e1 = arith.select %ok1, %c0, %r1 : i64
      %bvbad = arith.cmpi slt, %bv, %c0 : i64
      %e2 = arith.select %bvbad, %bv, %e1 : i64
      %nbad = arith.cmpi slt, %n, %c0 : i64
      %e3 = arith.select %nbad, %n, %e2 : i64
      %fine = arith.cmpi eq, %e3, %c0 : i64
      %rr = scf.if %fine -> (i64) {
        %lb = llvm.mlir.addressof @s_base : !llvm.ptr
        func.call @str(%ctx, %lb) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @version(%ctx, %bv) : (!llvm.ptr, i64) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
        %shown = arith.minui %n, %c256 : i64
        %yn = llvm.mlir.addressof @w_yesno : !llvm.ptr
        %err = scf.for %i = %c0 to %shown step %c1 iter_args(%e = %c0) -> (i64) : i64 {
          %id = func.call @load_u8(%ids, %i) : (!llvm.ptr, i64) -> i64
          %lp = llvm.mlir.addressof @s_protocol : !llvm.ptr
          func.call @str(%ctx, %lp) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @hex(%ctx, %id) : (!llvm.ptr, i64) -> ()
          func.call @sp(%ctx) : (!llvm.ptr) -> ()
          %pv = llvm.call @scmi_protocol_version(%id) : (i64) -> i64
          %pvbad = arith.cmpi slt, %pv, %c0 : i64
          scf.if %pvbad {
            %q = llvm.mlir.addressof @s_q : !llvm.ptr
            func.call @str(%ctx, %q) : (!llvm.ptr, !llvm.ptr) -> ()
          } else {
            func.call @version(%ctx, %pv) : (!llvm.ptr, i64) -> ()
          }
          // The protocol's notification command: POWER_STATE_NOTIFY (6),
          // SYSTEM_POWER_STATE_NOTIFY (5), PERFORMANCE_NOTIFY_LIMITS (9),
          // CLOCK_RATE_NOTIFY (9), SENSOR_TRIP_POINT_NOTIFY (4),
          // RESET_NOTIFY (5), POWERCAP_CAP_NOTIFY (10); the voltage and pin
          // control protocols have none.
          %ntab = llvm.mlir.addressof @scmi_notify_msg : !llvm.ptr
          %c16i = arith.constant 16 : i64
          %c8i = arith.constant 10 : i64
          %rel = arith.subi %id, %c16i : i64
          %inr = arith.cmpi ult, %rel, %c8i : i64
          %msg = scf.if %inr -> (i64) {
            %mp = llvm.getelementptr %ntab[%rel] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %mv = llvm.load %mp : !llvm.ptr -> i64
            scf.yield %mv : i64
          } else {
            %none = arith.constant 0 : i64
            scf.yield %none : i64
          }
          %known = arith.cmpi ne, %msg, %c0 : i64
          %ms = scf.if %known -> (i64) {
            %s = llvm.call @scmi_message_supported(%id, %msg) : (i64, i64) -> i64
            %sok = arith.cmpi sge, %s, %c0 : i64
            scf.if %sok {
              %ln = llvm.mlir.addressof @s_notif : !llvm.ptr
              func.call @str(%ctx, %ln) : (!llvm.ptr, !llvm.ptr) -> ()
              %t = func.call @sh_word_nth(%yn, %s) : (!llvm.ptr, i64) -> !llvm.ptr
              func.call @str(%ctx, %t) : (!llvm.ptr, !llvm.ptr) -> ()
            }
            %x = arith.select %sok, %c0, %s : i64
            scf.yield %x : i64
          } else {
            scf.yield %c0 : i64
          }
          %xe = func.call @scmi_proto_extra(%ctx, %id) : (!llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          %clean = arith.cmpi eq, %e, %c0 : i64
          %ms2 = func.call @err2(%ms, %xe) : (i64, i64) -> i64
          %e4 = arith.select %pvbad, %pv, %ms2 : i64
          %e5 = arith.select %clean, %e4, %e : i64
          scf.yield %e5 : i64
        }
        %lg = llvm.mlir.addressof @scmi_events_lost : !llvm.ptr
        %lost = llvm.load %lg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %ll = llvm.mlir.addressof @s_lost : !llvm.ptr
        func.call @line(%ctx, %ll, %lost) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %st = func.call @check(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %st : i64
      } else {
        %f = func.call @fail(%ctx, %name, %e3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // value x 10^exp (exp in -16..15) and the unit of sensor type `type`.
  func.func private @reading(%ctx: !llvm.ptr, %v: i64, %exp: i64, %type: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %zero = arith.constant 48 : i8
    %minus = arith.constant 45 : i8
    %neg = arith.cmpi slt, %exp, %c0 : i64
    scf.if %neg {
      %d = arith.subi %c0, %exp : i64
      %unit = scf.for %i = %c0 to %d step %c1 iter_args(%u = %c1) -> (i64) : i64 {
        %u2 = arith.muli %u, %c10 : i64
        scf.yield %u2 : i64
      }
      %vneg = arith.cmpi slt, %v, %c0 : i64
      scf.if %vneg {
        func.call @chr(%ctx, %minus) : (!llvm.ptr, i8) -> ()
      }
      %mag0 = arith.subi %c0, %v : i64
      %mag = arith.select %vneg, %mag0, %v : i64
      %r = llvm.call @sh_putfrac(%ctx, %mag, %unit, %d) : (!llvm.ptr, i64, i64, i64) -> i64
    } else {
      func.call @inum(%ctx, %v) : (!llvm.ptr, i64) -> ()
      %nz = arith.cmpi ne, %v, %c0 : i64
      scf.if %nz {
        scf.for %i = %c0 to %exp step %c1 : i64 {
          func.call @chr(%ctx, %zero) : (!llvm.ptr, i8) -> ()
        }
      }
    }
    func.call @sp(%ctx) : (!llvm.ptr) -> ()
    %named = arith.cmpi ule, %type, %c20 : i64
    scf.if %named {
      %ul = llvm.mlir.addressof @w_units : !llvm.ptr
      %un = func.call @sh_word_nth(%ul, %type) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @str(%ctx, %un) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %lu = llvm.mlir.addressof @s_unit : !llvm.ptr
      func.call @str(%ctx, %lu) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %type) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Every sensor: id, name, reading with its unit (or the read's errno
  // name, "error -<n>" without one).
  func.func private @scmi_sensors(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %dsz = layout.size @scmi_sensor_desc
    %total = arith.muli %dsz, %c64 : i64
    %descs = llvm.call @alloc(%total) : (i64) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n_oom = llvm.icmp "eq" %descs, %n_z : !llvm.ptr
    %n = scf.if %n_oom -> (i64) {
      %n_e = arith.constant -12 : i64
      scf.yield %n_e : i64
    } else {
      %n_v = llvm.call @scmi_sensor_list(%descs, %c64) : (!llvm.ptr, i64) -> i64
      scf.yield %n_v : i64
    }
    %bad = arith.cmpi slt, %n, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = func.call @fail(%ctx, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %shown = arith.minui %n, %c64 : i64
      %nm = llvm.alloca %c17 x i8 : (i64) -> !llvm.ptr
      %rsz = layout.size @scmi_sensor_reading
      %rd = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      scf.for %i = %c0 to %shown step %c1 : i64 {
        %o = arith.muli %i, %dsz : i64
        %d = llvm.getelementptr %descs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %id32 = layout.load %d, @scmi_sensor_desc::@id : !llvm.ptr -> i32
        %id = arith.extui %id32 : i32 to i64
        %hi32 = layout.load %d, @scmi_sensor_desc::@attributes_high : !llvm.ptr -> i32
        %hi = arith.extui %hi32 : i32 to i64
        %np = layout.addr %d, @scmi_sensor_desc::@name : !llvm.ptr
        %m = llvm.call @memcpy(%nm, %np, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %ep = llvm.getelementptr %nm[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %z8, %ep : i8, !llvm.ptr
        func.call @pad(%ctx, %id, %c3) : (!llvm.ptr, i64, i64) -> ()
        func.call @sp(%ctx) : (!llvm.ptr) -> ()
        %w = llvm.call @sh_puts_pad(%ctx, %nm, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        func.call @sp(%ctx) : (!llvm.ptr) -> ()
        %g = llvm.call @scmi_sensor_read(%id, %rd) : (i64, !llvm.ptr) -> i64
        %gbad = arith.cmpi slt, %g, %c0 : i64
        scf.if %gbad {
          %en = llvm.call @sh_errname(%g) : (i64) -> !llvm.ptr
          %null = llvm.mlir.zero : !llvm.ptr
          %known = llvm.icmp "ne" %en, %null : !llvm.ptr
          scf.if %known {
            func.call @str(%ctx, %en) : (!llvm.ptr, !llvm.ptr) -> ()
          } else {
            %le = llvm.mlir.addressof @s_error : !llvm.ptr
            func.call @str(%ctx, %le) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @inum(%ctx, %g) : (!llvm.ptr, i64) -> ()
          }
        } else {
          %v = layout.load %rd, @scmi_sensor_reading::@value : !llvm.ptr -> i64
          %type = arith.andi %hi, %c255 : i64
          %e0 = arith.shrui %hi, %c11 : i64
          %e5 = arith.andi %e0, %c31 : i64
          %isneg = arith.cmpi uge, %e5, %c16 : i64
          %eneg = arith.subi %e5, %c32 : i64
          %exp = arith.select %isneg, %eneg, %e5 : i64
          func.call @reading(%ctx, %v, %exp, %type) : (!llvm.ptr, i64, i64, i64) -> ()
        }
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      scf.yield %c0 : i64
    }
    llvm.call @free(%descs) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // sensor <id> <on|off>: SENSOR_CONFIG_SET enable bit.
  func.func private @scmi_sensor_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %id:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %wl = llvm.mlir.addressof @w_onoff : !llvm.ptr
    %on = func.call @sh_arg_word(%ctx, %c3, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %p = arith.cmpi eq, %id#1, %c0 : i64
    %k = arith.cmpi sge, %on, %c0 : i64
    %ok = arith.andi %p, %k : i1
    %r = scf.if %ok -> (i64) {
      %s = llvm.call @scmi_sensor_config_set(%id#0, %on) : (i64, i64) -> i64
      %sbad = arith.cmpi slt, %s, %c0 : i64
      %x = scf.if %sbad -> (i64) {
        %f = func.call @fail(%ctx, %name, %s) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %l = llvm.mlir.addressof @s_sensor : !llvm.ptr
        func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %id#0) : (!llvm.ptr, i64) -> ()
        func.call @sp(%ctx) : (!llvm.ptr) -> ()
        %t = func.call @sh_word_nth(%wl, %on) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @str(%ctx, %t) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // trip <id> <tp> <off|rising|falling|both> <value>; arming a trip point
  // also enables the sensor's SENSOR_TRIP_POINT_EVENTs.
  func.func private @scmi_trip(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %id:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %tp:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %wl = llvm.mlir.addressof @w_trip : !llvm.ptr
    %ctrl = func.call @sh_arg_word(%ctx, %c4, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %val:2 = func.call @sh_arg_i64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
    %e0 = arith.ori %id#1, %tp#1 : i64
    %e1 = arith.ori %e0, %val#1 : i64
    %p = arith.cmpi eq, %e1, %c0 : i64
    %k = arith.cmpi sge, %ctrl, %c0 : i64
    %ok = arith.andi %p, %k : i1
    %r = scf.if %ok -> (i64) {
      %t = llvm.call @scmi_sensor_trip_config(%id#0, %tp#0, %ctrl, %val#0) : (i64, i64, i64, i64) -> i64
      %armed = arith.cmpi ne, %ctrl, %c0 : i64
      %tok = arith.cmpi eq, %t, %c0 : i64
      %notify = arith.andi %armed, %tok : i1
      %n = scf.if %notify -> (i64) {
        %x = llvm.call @scmi_sensor_trip_notify(%id#0, %c1) : (i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %t : i64
      }
      %nbad = arith.cmpi slt, %n, %c0 : i64
      %x = scf.if %nbad -> (i64) {
        %f = func.call @fail(%ctx, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %l = llvm.mlir.addressof @s_sensor : !llvm.ptr
        func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %id#0) : (!llvm.ptr, i64) -> ()
        %lt = llvm.mlir.addressof @s_trip : !llvm.ptr
        func.call @str(%ctx, %lt) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %tp#0) : (!llvm.ptr, i64) -> ()
        func.call @sp(%ctx) : (!llvm.ptr) -> ()
        %cn = func.call @sh_word_nth(%wl, %ctrl) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @str(%ctx, %cn) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @sp(%ctx) : (!llvm.ptr) -> ()
        func.call @inum(%ctx, %val#0) : (!llvm.ptr, i64) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Power state: "on" (0), "off" (0x40000000) or the state in hex.
  func.func private @pstate(%ctx: !llvm.ptr, %s: i64) {
    %c0 = arith.constant 0 : i64
    %off = arith.constant 1073741824 : i64
    %ison = arith.cmpi eq, %s, %c0 : i64
    %isoff = arith.cmpi eq, %s, %off : i64
    %plain = arith.ori %ison, %isoff : i1
    scf.if %plain {
      %a = llvm.mlir.addressof @s_state_on : !llvm.ptr
      %b = llvm.mlir.addressof @s_state_off : !llvm.ptr
      %p = llvm.select %ison, %a, %b : i1, !llvm.ptr
      func.call @str(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      func.call @hex(%ctx, %s) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // power <domain> [on|off|<state> | notify <on|off>]
  func.func private @scmi_power(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %off = arith.constant 1073741824 : i64
    %u32 = arith.constant 4294967295 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
    %wl = llvm.mlir.addressof @w_onoff : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %d:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %dok = arith.cmpi eq, %d#1, %c0 : i64
    %sn = llvm.mlir.addressof @s_notify : !llvm.ptr
    %isn = llvm.call @sh_arg_is(%ctx, %c3, %sn) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %five = arith.cmpi eq, %argc, %c5 : i64
    %four = arith.cmpi eq, %argc, %c4 : i64
    %nfy = arith.andi %five, %isn : i1
    %on = func.call @sh_arg_word(%ctx, %c4, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    // 0 get, 1 set, 2 notify, -1 bad
    %setw = func.call @sh_arg_word(%ctx, %c3, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %named = arith.cmpi sge, %setw, %c0 : i64
    %num:2 = scf.if %four -> (i64, i64) {
      %x:2 = scf.if %named -> (i64, i64) {
        // off 0 -> OFF state, on 1 -> ON state
        %isoff = arith.cmpi eq, %setw, %c0 : i64
        %st = arith.select %isoff, %off, %c0 : i64
        scf.yield %c0, %st : i64, i64
      } else {
        %y:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
        scf.yield %y#1, %y#0 : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %stok0 = arith.cmpi eq, %num#0, %c0 : i64
    %stok1 = arith.cmpi ule, %num#1, %u32 : i64
    %stok = arith.andi %stok0, %stok1 : i1
    %isget = arith.cmpi eq, %argc, %c3 : i64
    %isset = arith.andi %four, %stok : i1
    %onok = arith.cmpi sge, %on, %c0 : i64
    %isnfy = arith.andi %nfy, %onok : i1
    %cm1 = arith.constant -1 : i64
    %s2 = arith.select %isnfy, %c2, %cm1 : i64
    %s1 = arith.select %isset, %c1, %s2 : i64
    %sel = arith.select %isget, %c0, %s1 : i64
    %known = arith.cmpi sge, %sel, %c0 : i64
    %go = arith.andi %known, %dok : i1
    %r = scf.if %go -> (i64) {
      %isnotify = arith.cmpi eq, %sel, %c2 : i64
      %x = scf.if %isnotify -> (i64) {
        %n = llvm.call @scmi_power_notify(%d#0, %on) : (i64, i64) -> i64
        %nbad = arith.cmpi slt, %n, %c0 : i64
        %y = scf.if %nbad -> (i64) {
          %f = func.call @fail(%ctx, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %l = llvm.mlir.addressof @s_domain : !llvm.ptr
          func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %d#0) : (!llvm.ptr, i64) -> ()
          %ln = llvm.mlir.addressof @s_notifs : !llvm.ptr
          func.call @str(%ctx, %ln) : (!llvm.ptr, !llvm.ptr) -> ()
          %t = func.call @sh_word_nth(%wl, %on) : (!llvm.ptr, i64) -> !llvm.ptr
          func.call @str(%ctx, %t) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %y : i64
      } else {
        %isset2 = arith.cmpi eq, %sel, %c1 : i64
        %s = scf.if %isset2 -> (i64) {
          %y = llvm.call @scmi_power_state_set(%d#0, %num#1, %c0) : (i64, i64, i64) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %c0 : i64
        }
        %sbad = arith.cmpi slt, %s, %c0 : i64
        %g = scf.if %sbad -> (i64) {
          scf.yield %s : i64
        } else {
          %y = llvm.call @scmi_power_state_get(%d#0) : (i64) -> i64
          scf.yield %y : i64
        }
        %gbad = arith.cmpi slt, %g, %c0 : i64
        %y = scf.if %gbad -> (i64) {
          %f = func.call @fail(%ctx, %name, %g) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %l = llvm.mlir.addressof @s_domain : !llvm.ptr
          func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %d#0) : (!llvm.ptr, i64) -> ()
          func.call @sp(%ctx) : (!llvm.ptr) -> ()
          func.call @pstate(%ctx, %g) : (!llvm.ptr, i64) -> ()
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // 32-bit little-endian word i of a notification payload.
  func.func private @pword(%p: !llvm.ptr, %i: i64) -> i64 {
    %wp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %w = llvm.load %wp {alignment = 4 : i64} : !llvm.ptr -> i32
    %v = arith.extui %w : i32 to i64
    return %v : i64
  }

  // wait [timeout-ms]: the next notification, decoded for
  // POWER_STATE_CHANGED {agent, domain, state} and SENSOR_TRIP_POINT_EVENT
  // {agent, sensor, direction << 16 | trip point}.
  func.func private @scmi_wait(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c21 = arith.constant 21 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %ms = arith.constant 1000000 : i64
    %dflt = arith.constant 5000 : i64
    %maxms = arith.constant 3600000 : i64
    %etimedout = arith.constant -110 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %has = arith.cmpi ugt, %argc, %c2 : i64
    %t:2 = scf.if %has -> (i64, i64) {
      %x:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %x#1, %x#0 : i64, i64
    } else {
      scf.yield %c0, %dflt : i64, i64
    }
    %p = arith.cmpi eq, %t#0, %c0 : i64
    %inr = arith.cmpi ule, %t#1, %maxms : i64
    %ok = arith.andi %p, %inr : i1
    %r = scf.if %ok -> (i64) {
      %isz = layout.size @scmi_event_info
      %info = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %pl = llvm.alloca %c64 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %tns = arith.muli %t#1, %ms : i64
      %got = llvm.call @scmi_event_wait(%info, %pl, %c64, %tns) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %none = arith.cmpi eq, %got, %c0 : i64
      %x = scf.if %none -> (i64) {
        %f = func.call @fail(%ctx, %name, %etimedout) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %proto = layout.load %info, @scmi_event_info::@proto : !llvm.ptr -> i64
        %msg = layout.load %info, @scmi_event_info::@msg : !llvm.ptr -> i64
        %len = layout.load %info, @scmi_event_info::@len : !llvm.ptr -> i64
        %m0 = arith.cmpi eq, %msg, %c0 : i64
        %full = arith.cmpi uge, %len, %c12 : i64
        %plain = arith.andi %m0, %full : i1
        %ispow0 = arith.cmpi eq, %proto, %c17 : i64
        %issen0 = arith.cmpi eq, %proto, %c21 : i64
        %ispow = arith.andi %ispow0, %plain : i1
        %issen = arith.andi %issen0, %plain : i1
        %w1 = func.call @pword(%pl, %c1) : (!llvm.ptr, i64) -> i64
        %w2 = func.call @pword(%pl, %c2) : (!llvm.ptr, i64) -> i64
        scf.if %ispow {
          %l = llvm.mlir.addressof @s_pdomain : !llvm.ptr
          func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %w1) : (!llvm.ptr, i64) -> ()
          func.call @sp(%ctx) : (!llvm.ptr) -> ()
          func.call @pstate(%ctx, %w2) : (!llvm.ptr, i64) -> ()
        }
        scf.if %issen {
          %l = llvm.mlir.addressof @s_sensor : !llvm.ptr
          func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %w1) : (!llvm.ptr, i64) -> ()
          %lt = llvm.mlir.addressof @s_trip : !llvm.ptr
          func.call @str(%ctx, %lt) : (!llvm.ptr, !llvm.ptr) -> ()
          %tp = arith.andi %w2, %c255 : i64
          func.call @num(%ctx, %tp) : (!llvm.ptr, i64) -> ()
          %dir0 = arith.shrui %w2, %c16 : i64
          %dir = arith.andi %dir0, %c1 : i64
          %isup = arith.cmpi ne, %dir, %c0 : i64
          %a = llvm.mlir.addressof @s_up : !llvm.ptr
          %b = llvm.mlir.addressof @s_down : !llvm.ptr
          %dn = llvm.select %isup, %a, %b : i1, !llvm.ptr
          func.call @str(%ctx, %dn) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %known = arith.ori %ispow, %issen : i1
        scf.if %known {
        } else {
          %l = llvm.mlir.addressof @s_protocol : !llvm.ptr
          func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @hex(%ctx, %proto) : (!llvm.ptr, i64) -> ()
          %lm = llvm.mlir.addressof @s_message : !llvm.ptr
          func.call @str(%ctx, %lm) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @hex(%ctx, %msg) : (!llvm.ptr, i64) -> ()
          func.call @sp(%ctx) : (!llvm.ptr) -> ()
          func.call @num(%ctx, %len) : (!llvm.ptr, i64) -> ()
          %lb = llvm.mlir.addressof @s_bytes : !llvm.ptr
          func.call @str(%ctx, %lb) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- scmi: clock, performance, reset, voltage, power capping ---------===//

  llvm.func @scmi_proto_attributes(i64) -> i64
  llvm.func @scmi_domain_attributes(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @scmi_describe(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scmi_clock_rate_get(i64) -> i64
  llvm.func @scmi_clock_rate_set(i64, i64, i64) -> i64
  llvm.func @scmi_clock_enable(i64, i64) -> i64
  llvm.func @scmi_clock_config_get(i64) -> i64
  llvm.func @scmi_clock_notify(i64, i64) -> i64
  llvm.func @scmi_perf_level_get(i64) -> i64
  llvm.func @scmi_perf_level_set(i64, i64) -> i64
  llvm.func @scmi_perf_limits_get(i64, !llvm.ptr) -> i64
  llvm.func @scmi_perf_limits_set(i64, i64, i64) -> i64
  llvm.func @scmi_perf_notify(i64, i64, i64) -> i64
  llvm.func @scmi_reset(i64, i64, i64) -> i64
  llvm.func @scmi_reset_notify(i64, i64) -> i64
  llvm.func @scmi_voltage_config_get(i64) -> i64
  llvm.func @scmi_voltage_config_set(i64, i64) -> i64
  llvm.func @scmi_voltage_level_get(i64, !llvm.ptr) -> i64
  llvm.func @scmi_voltage_level_set(i64, i64) -> i64
  llvm.func @scmi_powercap_cap_get(i64) -> i64
  llvm.func @scmi_powercap_cap_set(i64, i64) -> i64
  llvm.func @scmi_powercap_pai_get(i64) -> i64
  llvm.func @scmi_powercap_pai_set(i64, i64) -> i64
  llvm.func @scmi_powercap_measure(i64, !llvm.ptr) -> i64
  llvm.func @scmi_powercap_notify(i64, i64) -> i64
  llvm.func @scmi_powercap_measure_notify(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @s_clock("clock \00")
  llvm.mlir.global internal constant @s_perf("perf \00")
  llvm.mlir.global internal constant @s_reset("reset \00")
  llvm.mlir.global internal constant @s_voltage("voltage \00")
  llvm.mlir.global internal constant @s_powercap("powercap \00")
  llvm.mlir.global internal constant @s_hz(" Hz \00")
  llvm.mlir.global internal constant @s_rates(" rates \00")
  llvm.mlir.global internal constant @s_level(" level \00")
  llvm.mlir.global internal constant @s_limits(" limits \00")
  llvm.mlir.global internal constant @s_levels(" levels \00")
  llvm.mlir.global internal constant @s_latency(" latency \00")
  llvm.mlir.global internal constant @s_notify_sp(" notify \00")
  llvm.mlir.global internal constant @s_uv(" uV \00")
  llvm.mlir.global internal constant @s_cap(" cap \00")
  llvm.mlir.global internal constant @s_pai(" pai \00")
  llvm.mlir.global internal constant @s_power(" power \00")
  llvm.mlir.global internal constant @s_dash("-\00")
  llvm.mlir.global internal constant @s_slash("/\00")
  llvm.mlir.global internal constant @s_watch("watch\00")
  llvm.mlir.global internal constant @s_limits_w("limits\00")
  llvm.mlir.global internal constant @s_pai_w("pai\00")
  llvm.mlir.global internal constant @s_rst_issued(" reset\0A\00")
  // Power units of POWERCAP_DOMAIN_ATTRIBUTES bits 24:23.
  llvm.mlir.global internal constant @w_punit("\00 uW\00 mW\00\00\00")
  llvm.mlir.global internal constant @w_perfn("limits\00level\00\00")

  // The first error of a and b (negative), else 0.
  func.func private @err2(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %abad = arith.cmpi slt, %a, %c0 : i64
    %bbad = arith.cmpi slt, %b, %c0 : i64
    %x = arith.select %bbad, %b, %c0 : i64
    %r = arith.select %abad, %a, %x : i64
    return %r : i64
  }
  // A name field of up to 16 bytes, NUL-terminated or not.
  func.func private @name16(%ctx: !llvm.ptr, %p: !llvm.ptr) {
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %z = arith.constant 0 : i8
    %b = llvm.alloca %c17 x i8 : (i64) -> !llvm.ptr
    "llvm.intr.memcpy"(%b, %p, %c16) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %e = llvm.getelementptr %b[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %z, %e : i8, !llvm.ptr
    func.call @str(%ctx, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
  // "<label><id> " then the name at offset off of attribute block a.
  func.func private @sc_head(%ctx: !llvm.ptr, %label: !llvm.ptr, %id: i64, %a: !llvm.ptr, %off: i64) {
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %id) : (!llvm.ptr, i64) -> ()
    func.call @sp(%ctx) : (!llvm.ptr) -> ()
    %np = llvm.getelementptr %a[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @name16(%ctx, %np) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
  // A described set: n entries, or the segment "low-high/step" (entries of
  // esz bytes: 8 unsigned or 4 signed).
  func.func private @sc_set(%ctx: !llvm.ptr, %n: i64, %buf: !llvm.ptr, %seg: !llvm.ptr, %esz: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %s = llvm.load %seg : !llvm.ptr -> i64
    %isseg = arith.cmpi ne, %s, %c0 : i64
    scf.if %isseg {
      %wide = arith.cmpi eq, %esz, %c8 : i64
      %dash = llvm.mlir.addressof @s_dash : !llvm.ptr
      %slash = llvm.mlir.addressof @s_slash : !llvm.ptr
      scf.if %wide {
        %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %p2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %lo = llvm.load %buf : !llvm.ptr -> i64
        %hi = llvm.load %p1 : !llvm.ptr -> i64
        %st = llvm.load %p2 : !llvm.ptr -> i64
        func.call @num(%ctx, %lo) : (!llvm.ptr, i64) -> ()
        func.call @str(%ctx, %dash) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %hi) : (!llvm.ptr, i64) -> ()
        func.call @str(%ctx, %slash) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %st) : (!llvm.ptr, i64) -> ()
      } else {
        %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i32
        %p2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i32
        %lo32 = llvm.load %buf : !llvm.ptr -> i32
        %hi32 = llvm.load %p1 : !llvm.ptr -> i32
        %st32 = llvm.load %p2 : !llvm.ptr -> i32
        %lo = arith.extsi %lo32 : i32 to i64
        %hi = arith.extsi %hi32 : i32 to i64
        %st = arith.extsi %st32 : i32 to i64
        func.call @inum(%ctx, %lo) : (!llvm.ptr, i64) -> ()
        func.call @str(%ctx, %dash) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @inum(%ctx, %hi) : (!llvm.ptr, i64) -> ()
        func.call @str(%ctx, %slash) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @inum(%ctx, %st) : (!llvm.ptr, i64) -> ()
      }
    } else {
      func.call @num(%ctx, %n) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // clock <id> <name> <rate> Hz <on|off> rates <count | low-high/step>
  func.func private @show_clock(%ctx: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %pc = layout.constant @SCMI_CLOCK
    %asz = layout.size @scmi_clock_attrs
    %a = llvm.alloca %asz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %rb = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %seg = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @scmi_domain_attributes(%pc, %id, %a, %asz) : (i64, i64, !llvm.ptr, i64) -> i64
    %rate = llvm.call @scmi_clock_rate_get(%id) : (i64) -> i64
    %cfg = llvm.call @scmi_clock_config_get(%id) : (i64) -> i64
    %cnt = llvm.call @scmi_describe(%pc, %id, %rb, %c32, %seg) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e0 = func.call @err2(%n, %rate) : (i64, i64) -> i64
    %e1 = func.call @err2(%cfg, %cnt) : (i64, i64) -> i64
    %e = func.call @err2(%e0, %e1) : (i64, i64) -> i64
    %fine = arith.cmpi eq, %e, %c0 : i64
    scf.if %fine {
      %l = llvm.mlir.addressof @s_clock : !llvm.ptr
      %no = layout.offset @scmi_clock_attrs::@name
      func.call @sc_head(%ctx, %l, %id, %a, %no) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sp(%ctx) : (!llvm.ptr) -> ()
      func.call @num(%ctx, %rate) : (!llvm.ptr, i64) -> ()
      %lh = llvm.mlir.addressof @s_hz : !llvm.ptr
      func.call @str(%ctx, %lh) : (!llvm.ptr, !llvm.ptr) -> ()
      %on = arith.andi %cfg, %c1 : i64
      %wl = llvm.mlir.addressof @w_onoff : !llvm.ptr
      %t = func.call @sh_word_nth(%wl, %on) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @str(%ctx, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      %lr = llvm.mlir.addressof @s_rates : !llvm.ptr
      func.call @str(%ctx, %lr) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @sc_set(%ctx, %cnt, %rb, %seg, %c8) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %e : i64
  }

  // perf <id> <name> level <level> limits <min>-<max> levels <count>
  func.func private @show_perf(%ctx: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c320 = arith.constant 320 : i64
    %pp = layout.constant @SCMI_PERF
    %asz = layout.size @scmi_perf_attrs
    %psz = layout.size @scmi_pair_p
    %a = llvm.alloca %asz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %lim = llvm.alloca %psz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %lb = llvm.alloca %c320 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %seg = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @scmi_domain_attributes(%pp, %id, %a, %asz) : (i64, i64, !llvm.ptr, i64) -> i64
    %lv = llvm.call @scmi_perf_level_get(%id) : (i64) -> i64
    %li = llvm.call @scmi_perf_limits_get(%id, %lim) : (i64, !llvm.ptr) -> i64
    %cnt = llvm.call @scmi_describe(%pp, %id, %lb, %c16, %seg) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e0 = func.call @err2(%n, %lv) : (i64, i64) -> i64
    %e1 = func.call @err2(%li, %cnt) : (i64, i64) -> i64
    %e = func.call @err2(%e0, %e1) : (i64, i64) -> i64
    %fine = arith.cmpi eq, %e, %c0 : i64
    scf.if %fine {
      %l = llvm.mlir.addressof @s_perf : !llvm.ptr
      %no = layout.offset @scmi_perf_attrs::@name
      func.call @sc_head(%ctx, %l, %id, %a, %no) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %ll = llvm.mlir.addressof @s_level : !llvm.ptr
      func.call @str(%ctx, %ll) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %lv) : (!llvm.ptr, i64) -> ()
      %lm = llvm.mlir.addressof @s_limits : !llvm.ptr
      func.call @str(%ctx, %lm) : (!llvm.ptr, !llvm.ptr) -> ()
      %mx32 = layout.load %lim, @scmi_pair_p::@a : !llvm.ptr -> i32
      %mn32 = layout.load %lim, @scmi_pair_p::@b : !llvm.ptr -> i32
      %mx = arith.extui %mx32 : i32 to i64
      %mn = arith.extui %mn32 : i32 to i64
      func.call @num(%ctx, %mn) : (!llvm.ptr, i64) -> ()
      %dash = llvm.mlir.addressof @s_dash : !llvm.ptr
      func.call @str(%ctx, %dash) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %mx) : (!llvm.ptr, i64) -> ()
      %lls = llvm.mlir.addressof @s_levels : !llvm.ptr
      func.call @str(%ctx, %lls) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %cnt) : (!llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %e : i64
  }

  // reset <id> <name> latency <us|?> notify <yes|no>
  func.func private @show_reset(%ctx: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c30 = arith.constant 30 : i64
    %unknown = arith.constant 4294967295 : i64
    %pr = layout.constant @SCMI_RESET
    %asz = layout.size @scmi_reset_attrs
    %a = llvm.alloca %asz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @scmi_domain_attributes(%pr, %id, %a, %asz) : (i64, i64, !llvm.ptr, i64) -> i64
    %e = func.call @err2(%n, %c0) : (i64, i64) -> i64
    %fine = arith.cmpi eq, %e, %c0 : i64
    scf.if %fine {
      %l = llvm.mlir.addressof @s_reset : !llvm.ptr
      %no = layout.offset @scmi_reset_attrs::@name
      func.call @sc_head(%ctx, %l, %id, %a, %no) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %ll = llvm.mlir.addressof @s_latency : !llvm.ptr
      func.call @str(%ctx, %ll) : (!llvm.ptr, !llvm.ptr) -> ()
      %lat32 = layout.load %a, @scmi_reset_attrs::@latency : !llvm.ptr -> i32
      %lat = arith.extui %lat32 : i32 to i64
      %unk = arith.cmpi eq, %lat, %unknown : i64
      scf.if %unk {
        %q = llvm.mlir.addressof @s_q : !llvm.ptr
        func.call @str(%ctx, %q) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        func.call @num(%ctx, %lat) : (!llvm.ptr, i64) -> ()
      }
      %ln = llvm.mlir.addressof @s_notify_sp : !llvm.ptr
      func.call @str(%ctx, %ln) : (!llvm.ptr, !llvm.ptr) -> ()
      %at32 = layout.load %a, @scmi_reset_attrs::@attributes : !llvm.ptr -> i32
      %at = arith.extui %at32 : i32 to i64
      %nb0 = arith.shrui %at, %c30 : i64
      %nb = arith.andi %nb0, %c1 : i64
      %yn = llvm.mlir.addressof @w_yesno : !llvm.ptr
      %t = func.call @sh_word_nth(%yn, %nb) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @str(%ctx, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %e : i64
  }

  // voltage <id> <name> <uV> uV <on|off|mode> levels <count | low-high/step>
  func.func private @show_voltage(%ctx: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    %pv = layout.constant @SCMI_VOLTAGE
    %asz = layout.size @scmi_voltage_attrs
    %a = llvm.alloca %asz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %vb = llvm.alloca %c256 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %seg = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %uvp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @scmi_domain_attributes(%pv, %id, %a, %asz) : (i64, i64, !llvm.ptr, i64) -> i64
    %g = llvm.call @scmi_voltage_level_get(%id, %uvp) : (i64, !llvm.ptr) -> i64
    %mode = llvm.call @scmi_voltage_config_get(%id) : (i64) -> i64
    %cnt = llvm.call @scmi_describe(%pv, %id, %vb, %c64, %seg) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e0 = func.call @err2(%n, %g) : (i64, i64) -> i64
    %e1 = func.call @err2(%mode, %cnt) : (i64, i64) -> i64
    %e = func.call @err2(%e0, %e1) : (i64, i64) -> i64
    %fine = arith.cmpi eq, %e, %c0 : i64
    scf.if %fine {
      %l = llvm.mlir.addressof @s_voltage : !llvm.ptr
      %no = layout.offset @scmi_voltage_attrs::@name
      func.call @sc_head(%ctx, %l, %id, %a, %no) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sp(%ctx) : (!llvm.ptr) -> ()
      %uv = llvm.load %uvp : !llvm.ptr -> i64
      func.call @inum(%ctx, %uv) : (!llvm.ptr, i64) -> ()
      %lu = llvm.mlir.addressof @s_uv : !llvm.ptr
      func.call @str(%ctx, %lu) : (!llvm.ptr, !llvm.ptr) -> ()
      // Architectural modes OFF 0x0 and ON 0x7; others in hex.
      %off = arith.cmpi eq, %mode, %c0 : i64
      %on = arith.cmpi eq, %mode, %c7 : i64
      %arch = arith.ori %off, %on : i1
      scf.if %arch {
        %wl = llvm.mlir.addressof @w_onoff : !llvm.ptr
        %k = arith.extui %on : i1 to i64
        %t = func.call @sh_word_nth(%wl, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @str(%ctx, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        func.call @hex(%ctx, %mode) : (!llvm.ptr, i64) -> ()
      }
      %lls = llvm.mlir.addressof @s_levels : !llvm.ptr
      func.call @str(%ctx, %lls) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @sc_set(%ctx, %cnt, %vb, %seg, %c4) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %e : i64
  }

  // powercap <id> <name> cap <cap> pai <us> power <power><unit>
  func.func private @show_powercap(%ctx: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c23 = arith.constant 23 : i64
    %pc = layout.constant @SCMI_POWERCAP
    %asz = layout.size @scmi_powercap_attrs
    %psz = layout.size @scmi_pair_p
    %a = llvm.alloca %asz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %m = llvm.alloca %psz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @scmi_domain_attributes(%pc, %id, %a, %asz) : (i64, i64, !llvm.ptr, i64) -> i64
    %cap = llvm.call @scmi_powercap_cap_get(%id) : (i64) -> i64
    %pai = llvm.call @scmi_powercap_pai_get(%id) : (i64) -> i64
    %ms = llvm.call @scmi_powercap_measure(%id, %m) : (i64, !llvm.ptr) -> i64
    %e0 = func.call @err2(%n, %cap) : (i64, i64) -> i64
    %e1 = func.call @err2(%pai, %ms) : (i64, i64) -> i64
    %e = func.call @err2(%e0, %e1) : (i64, i64) -> i64
    %fine = arith.cmpi eq, %e, %c0 : i64
    scf.if %fine {
      %l = llvm.mlir.addressof @s_powercap : !llvm.ptr
      %no = layout.offset @scmi_powercap_attrs::@name
      func.call @sc_head(%ctx, %l, %id, %a, %no) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %lc = llvm.mlir.addressof @s_cap : !llvm.ptr
      func.call @str(%ctx, %lc) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %cap) : (!llvm.ptr, i64) -> ()
      %lp = llvm.mlir.addressof @s_pai : !llvm.ptr
      func.call @str(%ctx, %lp) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %pai) : (!llvm.ptr, i64) -> ()
      %lw = llvm.mlir.addressof @s_power : !llvm.ptr
      func.call @str(%ctx, %lw) : (!llvm.ptr, !llvm.ptr) -> ()
      %pw32 = layout.load %m, @scmi_pair_p::@a : !llvm.ptr -> i32
      %pw = arith.extui %pw32 : i32 to i64
      func.call @num(%ctx, %pw) : (!llvm.ptr, i64) -> ()
      %at32 = layout.load %a, @scmi_powercap_attrs::@attributes : !llvm.ptr -> i32
      %at = arith.extui %at32 : i32 to i64
      %u0 = arith.shrui %at, %c23 : i64
      %u = arith.andi %u0, %c3 : i64
      %wu = llvm.mlir.addressof @w_punit : !llvm.ptr
      %t = func.call @sh_word_nth(%wu, %u) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @str(%ctx, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %e : i64
  }

  // One domain line of protocol proto (0x13, 0x14, 0x16, 0x17, 0x18).
  func.func private @sc_show(%ctx: !llvm.ptr, %proto: i64, %id: i64) -> i64 {
    %pperf = layout.constant @SCMI_PERF
    %pclk = layout.constant @SCMI_CLOCK
    %prst = layout.constant @SCMI_RESET
    %pvolt = layout.constant @SCMI_VOLTAGE
    %k = arith.subi %proto, %pperf : i64
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v = func.call @show_perf(%ctx, %id) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 1 {
      %v = func.call @show_clock(%ctx, %id) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 3 {
      %v = func.call @show_reset(%ctx, %id) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 4 {
      %v = func.call @show_voltage(%ctx, %id) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    default {
      %v = func.call @show_powercap(%ctx, %id) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  // Every domain of proto (PROTOCOL_ATTRIBUTES bits 15:0).
  func.func private @sc_list(%ctx: !llvm.ptr, %proto: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m16 = arith.constant 65535 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %at = llvm.call @scmi_proto_attributes(%proto) : (i64) -> i64
    %bad = arith.cmpi slt, %at, %c0 : i64
    %e = scf.if %bad -> (i64) {
      scf.yield %at : i64
    } else {
      %n = arith.andi %at, %m16 : i64
      %x = scf.for %i = %c0 to %n step %c1 iter_args(%f = %c0) -> (i64) : i64 {
        %v = func.call @sc_show(%ctx, %proto, %i) : (!llvm.ptr, i64, i64) -> i64
        %f1 = func.call @err2(%f, %v) : (i64, i64) -> i64
        scf.yield %f1 : i64
      }
      scf.yield %x : i64
    }
    %r = func.call @check(%ctx, %name, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // After a set: the failure, or the domain's line.
  func.func private @sc_after(%ctx: !llvm.ptr, %proto: i64, %id: i64, %err: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %bad = arith.cmpi slt, %err, %c0 : i64
    %e = scf.if %bad -> (i64) {
      scf.yield %err : i64
    } else {
      %v = func.call @sc_show(%ctx, %proto, %id) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %v : i64
    }
    %r = func.call @check(%ctx, %name, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // After a notify command: the failure, or "<label><id> notifications
  // <on|off>".
  func.func private @sc_notified(%ctx: !llvm.ptr, %label: !llvm.ptr, %id: i64, %on: i64, %err: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %bad = arith.cmpi slt, %err, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = func.call @fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %id) : (!llvm.ptr, i64) -> ()
      %ln = llvm.mlir.addressof @s_notifs : !llvm.ptr
      func.call @str(%ctx, %ln) : (!llvm.ptr, !llvm.ptr) -> ()
      %wl = llvm.mlir.addressof @w_onoff : !llvm.ptr
      %t = func.call @sh_word_nth(%wl, %on) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @str(%ctx, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // clock [<id> <on|off|hz> | <id> notify <on|off>]: CLOCK_CONFIG_SET,
  // CLOCK_RATE_SET to the closest rate, CLOCK_RATE_NOTIFY.
  func.func private @scmi_clock_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %pc = layout.constant @SCMI_CLOCK
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %wl = llvm.mlir.addressof @w_onoff : !llvm.ptr
    %id:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %v:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %on3 = func.call @sh_arg_word(%ctx, %c3, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %on4 = func.call @sh_arg_word(%ctx, %c4, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %sn = llvm.mlir.addressof @s_notify : !llvm.ptr
    %isn = llvm.call @sh_arg_is(%ctx, %c3, %sn) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a2 = arith.cmpi eq, %argc, %c2 : i64
    %a4 = arith.cmpi eq, %argc, %c4 : i64
    %a5 = arith.cmpi eq, %argc, %c5 : i64
    %idok = arith.cmpi eq, %id#1, %c0 : i64
    %named = arith.cmpi sge, %on3, %c0 : i64
    %vok = arith.cmpi eq, %v#1, %c0 : i64
    %onok = arith.cmpi sge, %on4, %c0 : i64
    // 0 list, 1 on/off, 2 rate, 3 notify, -1 usage
    %t1 = arith.andi %a4, %named : i1
    %t2a = arith.andi %a4, %vok : i1
    %t3a = arith.andi %a5, %isn : i1
    %t3 = arith.andi %t3a, %onok : i1
    %s3 = arith.select %t3, %c3, %m1 : i64
    %s2 = arith.select %t2a, %c2, %s3 : i64
    %s1 = arith.select %t1, %c1, %s2 : i64
    %s0 = arith.select %idok, %s1, %m1 : i64
    %sel = arith.select %a2, %c0, %s0 : i64
    %ki = arith.index_cast %sel : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %x = func.call @sc_list(%ctx, %pc) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    case 1 {
      %e = llvm.call @scmi_clock_enable(%id#0, %on3) : (i64, i64) -> i64
      %x = func.call @sc_after(%ctx, %pc, %id#0, %e) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 2 {
      %e = llvm.call @scmi_clock_rate_set(%id#0, %v#0, %c2) : (i64, i64, i64) -> i64
      %x = func.call @sc_after(%ctx, %pc, %id#0, %e) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 3 {
      %e = llvm.call @scmi_clock_notify(%id#0, %on4) : (i64, i64) -> i64
      %l = llvm.mlir.addressof @s_clock : !llvm.ptr
      %x = func.call @sc_notified(%ctx, %l, %id#0, %on4, %e) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    default {
      %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // perf [<d> <level> | <d> limits <max> <min> | <d> notify <limits|level>
  // <on|off>].
  func.func private @scmi_perf_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %m1 = arith.constant -1 : i64
    %pp = layout.constant @SCMI_PERF
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %wl = llvm.mlir.addressof @w_onoff : !llvm.ptr
    %wk = llvm.mlir.addressof @w_perfn : !llvm.ptr
    %id:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %v3:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %v4:2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
    %v5:2 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
    %kind = func.call @sh_arg_word(%ctx, %c4, %wk) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %on5 = func.call @sh_arg_word(%ctx, %c5, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %sn = llvm.mlir.addressof @s_notify : !llvm.ptr
    %isn = llvm.call @sh_arg_is(%ctx, %c3, %sn) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %sl = llvm.mlir.addressof @s_limits_w : !llvm.ptr
    %isl = llvm.call @sh_arg_is(%ctx, %c3, %sl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a2 = arith.cmpi eq, %argc, %c2 : i64
    %a4 = arith.cmpi eq, %argc, %c4 : i64
    %a6 = arith.cmpi eq, %argc, %c6 : i64
    %idok = arith.cmpi eq, %id#1, %c0 : i64
    %v3ok = arith.cmpi eq, %v3#1, %c0 : i64
    %e45 = arith.ori %v4#1, %v5#1 : i64
    %v45ok = arith.cmpi eq, %e45, %c0 : i64
    %kok = arith.cmpi sge, %kind, %c0 : i64
    %onok = arith.cmpi sge, %on5, %c0 : i64
    // 0 list, 1 level, 2 limits, 3 notify, -1 usage
    %t1 = arith.andi %a4, %v3ok : i1
    %t2a = arith.andi %a6, %isl : i1
    %t2 = arith.andi %t2a, %v45ok : i1
    %t3a = arith.andi %a6, %isn : i1
    %t3b = arith.andi %kok, %onok : i1
    %t3 = arith.andi %t3a, %t3b : i1
    %s3 = arith.select %t3, %c3, %m1 : i64
    %s2 = arith.select %t2, %c2, %s3 : i64
    %s1 = arith.select %t1, %c1, %s2 : i64
    %s0 = arith.select %idok, %s1, %m1 : i64
    %sel = arith.select %a2, %c0, %s0 : i64
    %ki = arith.index_cast %sel : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %x = func.call @sc_list(%ctx, %pp) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    case 1 {
      %e = llvm.call @scmi_perf_level_set(%id#0, %v3#0) : (i64, i64) -> i64
      %x = func.call @sc_after(%ctx, %pp, %id#0, %e) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 2 {
      %e = llvm.call @scmi_perf_limits_set(%id#0, %v4#0, %v5#0) : (i64, i64, i64) -> i64
      %x = func.call @sc_after(%ctx, %pp, %id#0, %e) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 3 {
      %e = llvm.call @scmi_perf_notify(%id#0, %kind, %on5) : (i64, i64, i64) -> i64
      %l = llvm.mlir.addressof @s_perf : !llvm.ptr
      %x = func.call @sc_notified(%ctx, %l, %id#0, %on5, %e) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    default {
      %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // reset [<d> | <d> notify <on|off>]: an autonomous architectural cold
  // reset (RESET flags 1, reset_state 0), RESET_NOTIFY.
  func.func private @scmi_reset_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %pr = layout.constant @SCMI_RESET
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %wl = llvm.mlir.addressof @w_onoff : !llvm.ptr
    %id:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %on4 = func.call @sh_arg_word(%ctx, %c4, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %sn = llvm.mlir.addressof @s_notify : !llvm.ptr
    %isn = llvm.call @sh_arg_is(%ctx, %c3, %sn) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a2 = arith.cmpi eq, %argc, %c2 : i64
    %a3 = arith.cmpi eq, %argc, %c3 : i64
    %a5 = arith.cmpi eq, %argc, %c5 : i64
    %idok = arith.cmpi eq, %id#1, %c0 : i64
    %onok = arith.cmpi sge, %on4, %c0 : i64
    %t2a = arith.andi %a5, %isn : i1
    %t2 = arith.andi %t2a, %onok : i1
    %s2 = arith.select %t2, %c2, %m1 : i64
    %s1 = arith.select %a3, %c1, %s2 : i64
    %s0 = arith.select %idok, %s1, %m1 : i64
    %sel = arith.select %a2, %c0, %s0 : i64
    %ki = arith.index_cast %sel : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %x = func.call @sc_list(%ctx, %pr) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    case 1 {
      %e = llvm.call @scmi_reset(%id#0, %c1, %c0) : (i64, i64, i64) -> i64
      %bad = arith.cmpi slt, %e, %c0 : i64
      %x = scf.if %bad -> (i64) {
        %f = func.call @fail(%ctx, %name, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %l = llvm.mlir.addressof @s_reset : !llvm.ptr
        func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %id#0) : (!llvm.ptr, i64) -> ()
        %li = llvm.mlir.addressof @s_rst_issued : !llvm.ptr
        func.call @str(%ctx, %li) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    }
    case 2 {
      %e = llvm.call @scmi_reset_notify(%id#0, %on4) : (i64, i64) -> i64
      %l = llvm.mlir.addressof @s_reset : !llvm.ptr
      %x = func.call @sc_notified(%ctx, %l, %id#0, %on4, %e) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    default {
      %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // voltage [<d> <on|off|uV>]: VOLTAGE_CONFIG_SET (ON 0x7 / OFF 0x0) or
  // VOLTAGE_LEVEL_SET.
  func.func private @scmi_voltage_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %m1 = arith.constant -1 : i64
    %pv = layout.constant @SCMI_VOLTAGE
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %wl = llvm.mlir.addressof @w_onoff : !llvm.ptr
    %id:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %on3 = func.call @sh_arg_word(%ctx, %c3, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a2 = arith.cmpi eq, %argc, %c2 : i64
    %a4 = arith.cmpi eq, %argc, %c4 : i64
    %v3:2 = scf.if %a4 -> (i64, i64) {
      %x:2 = func.call @sh_arg_i64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %x#1, %x#0 : i64, i64
    } else {
      %einval = arith.constant -22 : i64
      scf.yield %einval, %c0 : i64, i64
    }
    %idok = arith.cmpi eq, %id#1, %c0 : i64
    %named = arith.cmpi sge, %on3, %c0 : i64
    %vok = arith.cmpi eq, %v3#0, %c0 : i64
    %t1 = arith.andi %a4, %named : i1
    %t2 = arith.andi %a4, %vok : i1
    %s2 = arith.select %t2, %c2, %m1 : i64
    %s1 = arith.select %t1, %c1, %s2 : i64
    %s0 = arith.select %idok, %s1, %m1 : i64
    %sel = arith.select %a2, %c0, %s0 : i64
    %ki = arith.index_cast %sel : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %x = func.call @sc_list(%ctx, %pv) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    case 1 {
      %on = arith.cmpi ne, %on3, %c0 : i64
      %mode = arith.select %on, %c7, %c0 : i64
      %e = llvm.call @scmi_voltage_config_set(%id#0, %mode) : (i64, i64) -> i64
      %x = func.call @sc_after(%ctx, %pv, %id#0, %e) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 2 {
      %e = llvm.call @scmi_voltage_level_set(%id#0, %v3#1) : (i64, i64) -> i64
      %x = func.call @sc_after(%ctx, %pv, %id#0, %e) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    default {
      %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // powercap [<d> <cap> | <d> pai <us> | <d> notify <on|off> | <d> watch
  // <low> <high> | <d> watch off].
  func.func private @scmi_powercap_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %m1 = arith.constant -1 : i64
    %pc = layout.constant @SCMI_POWERCAP
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %wl = llvm.mlir.addressof @w_onoff : !llvm.ptr
    %id:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %v3:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %v4:2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
    %v5:2 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
    %on4 = func.call @sh_arg_word(%ctx, %c4, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %sn = llvm.mlir.addressof @s_notify : !llvm.ptr
    %isn = llvm.call @sh_arg_is(%ctx, %c3, %sn) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %sp = llvm.mlir.addressof @s_pai_w : !llvm.ptr
    %isp = llvm.call @sh_arg_is(%ctx, %c3, %sp) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %sw = llvm.mlir.addressof @s_watch : !llvm.ptr
    %isw = llvm.call @sh_arg_is(%ctx, %c3, %sw) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a2 = arith.cmpi eq, %argc, %c2 : i64
    %a4 = arith.cmpi eq, %argc, %c4 : i64
    %a5 = arith.cmpi eq, %argc, %c5 : i64
    %a6 = arith.cmpi eq, %argc, %c6 : i64
    %idok = arith.cmpi eq, %id#1, %c0 : i64
    %v3ok = arith.cmpi eq, %v3#1, %c0 : i64
    %v4ok = arith.cmpi eq, %v4#1, %c0 : i64
    %e45 = arith.ori %v4#1, %v5#1 : i64
    %v45ok = arith.cmpi eq, %e45, %c0 : i64
    %onok = arith.cmpi sge, %on4, %c0 : i64
    %isoff = arith.cmpi eq, %on4, %c0 : i64
    // 0 list, 1 cap, 2 pai, 3 notify, 4 watch, 5 watch off, -1 usage
    %t1 = arith.andi %a4, %v3ok : i1
    %t2a = arith.andi %a5, %isp : i1
    %t2 = arith.andi %t2a, %v4ok : i1
    %t3a = arith.andi %a5, %isn : i1
    %t3 = arith.andi %t3a, %onok : i1
    %t4a = arith.andi %a6, %isw : i1
    %t4 = arith.andi %t4a, %v45ok : i1
    %t5a = arith.andi %a5, %isw : i1
    %t5 = arith.andi %t5a, %isoff : i1
    %s5 = arith.select %t5, %c5, %m1 : i64
    %s4 = arith.select %t4, %c4, %s5 : i64
    %s3 = arith.select %t3, %c3, %s4 : i64
    %s2 = arith.select %t2, %c2, %s3 : i64
    %s1 = arith.select %t1, %c1, %s2 : i64
    %s0 = arith.select %idok, %s1, %m1 : i64
    %sel = arith.select %a2, %c0, %s0 : i64
    %ki = arith.index_cast %sel : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %x = func.call @sc_list(%ctx, %pc) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    case 1 {
      %e = llvm.call @scmi_powercap_cap_set(%id#0, %v3#0) : (i64, i64) -> i64
      %x = func.call @sc_after(%ctx, %pc, %id#0, %e) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 2 {
      %e = llvm.call @scmi_powercap_pai_set(%id#0, %v4#0) : (i64, i64) -> i64
      %x = func.call @sc_after(%ctx, %pc, %id#0, %e) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 3 {
      %e = llvm.call @scmi_powercap_notify(%id#0, %on4) : (i64, i64) -> i64
      %l = llvm.mlir.addressof @s_powercap : !llvm.ptr
      %x = func.call @sc_notified(%ctx, %l, %id#0, %on4, %e) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 4 {
      %e = llvm.call @scmi_powercap_measure_notify(%id#0, %c1, %v4#0, %v5#0) : (i64, i64, i64, i64) -> i64
      %l = llvm.mlir.addressof @s_powercap : !llvm.ptr
      %x = func.call @sc_notified(%ctx, %l, %id#0, %c1, %e) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 5 {
      %e = llvm.call @scmi_powercap_measure_notify(%id#0, %c0, %c0, %c0) : (i64, i64, i64, i64) -> i64
      %l = llvm.mlir.addressof @s_powercap : !llvm.ptr
      %x = func.call @sc_notified(%ctx, %l, %id#0, %c0, %e) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    default {
      %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- scmi: system power state, pin control ---------------------------===//

  llvm.func @scmi_system_power_get() -> i64
  llvm.func @scmi_pinctrl_counts() -> i64
  llvm.func @scmi_pinctrl_describe(i64, i64, !llvm.ptr) -> i64
  llvm.func @scmi_pinctrl_list(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @scmi_pinctrl_settings(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scmi_pinctrl_configure(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @scmi_pinctrl_request(i64, i64) -> i64
  llvm.func @scmi_pinctrl_release(i64, i64) -> i64
  llvm.mlir.global internal constant @s_sysstate(" state \00")
  // SYSTEM_POWER_STATE_GET states 0..4 (DEN0056E §4.4.2.6).
  llvm.mlir.global internal constant @w_sysstate("shutdown\00cold-reset\00warm-reset\00power-up\00suspend\00\00")
  llvm.mlir.global internal constant @s_npins(" pins\00")
  llvm.mlir.global internal constant @s_ngroups(" groups\00")
  llvm.mlir.global internal constant @s_nfuncs(" functions\00")
  llvm.mlir.global internal constant @s_pin("pin \00")
  llvm.mlir.global internal constant @s_group("group \00")
  llvm.mlir.global internal constant @s_function("function \00")
  llvm.mlir.global internal constant @s_pfunction(" function \00")
  llvm.mlir.global internal constant @s_pnone("none\00")
  llvm.mlir.global internal constant @s_pgpio(" gpio\00")
  llvm.mlir.global internal constant @s_requested(" requested\0A\00")
  llvm.mlir.global internal constant @s_released(" released\0A\00")
  // Pin configuration types 0..20 (DEN0056E §4.11.2.7 Table 24), then
  // "function" (pin set's function selection).
  llvm.mlir.global internal constant @w_pincfg("default\00bias-bus-hold\00bias-disable\00bias-high-impedance\00bias-pull-up\00bias-pull-default\00bias-pull-down\00drive-open-drain\00drive-open-source\00drive-push-pull\00drive-strength\00input-debounce\00input-mode\00pull-mode\00input-value\00input-schmitt\00low-power-mode\00output-mode\00output-value\00power-source\00slew-rate\00function\00\00")
  llvm.mlir.global internal constant @w_pinop("set\00request\00release\00\00")

  // The info line's tail for protocol id: " state <state>" (0x12), " pins
  // <n> groups <n> functions <n>" (0x19); the error, else 0.
  func.func private @scmi_proto_extra(%ctx: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %m16 = arith.constant 65535 : i64
    %ps = layout.constant @SCMI_SYSTEM
    %pp = layout.constant @SCMI_PINCTRL
    %issys = arith.cmpi eq, %id, %ps : i64
    %ispin = arith.cmpi eq, %id, %pp : i64
    %r = scf.if %issys -> (i64) {
      %s = llvm.call @scmi_system_power_get() : () -> i64
      %ok = arith.cmpi sge, %s, %c0 : i64
      scf.if %ok {
        %l = llvm.mlir.addressof @s_sysstate : !llvm.ptr
        func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
        %named = arith.cmpi ule, %s, %c4 : i64
        scf.if %named {
          %w = llvm.mlir.addressof @w_sysstate : !llvm.ptr
          %t = func.call @sh_word_nth(%w, %s) : (!llvm.ptr, i64) -> !llvm.ptr
          func.call @str(%ctx, %t) : (!llvm.ptr, !llvm.ptr) -> ()
        } else {
          func.call @hex(%ctx, %s) : (!llvm.ptr, i64) -> ()
        }
      }
      %e = arith.select %ok, %c0, %s : i64
      scf.yield %e : i64
    } else {
      %rp = scf.if %ispin -> (i64) {
        %c = llvm.call @scmi_pinctrl_counts() : () -> i64
        %ok = arith.cmpi sge, %c, %c0 : i64
        scf.if %ok {
          %pins = arith.andi %c, %m16 : i64
          %g0 = arith.shrui %c, %c16 : i64
          %groups = arith.andi %g0, %m16 : i64
          %fns = arith.shrui %c, %c32 : i64
          %l1 = llvm.mlir.addressof @s_npins : !llvm.ptr
          func.call @str(%ctx, %l1) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @sp(%ctx) : (!llvm.ptr) -> ()
          func.call @num(%ctx, %pins) : (!llvm.ptr, i64) -> ()
          %l2 = llvm.mlir.addressof @s_ngroups : !llvm.ptr
          func.call @str(%ctx, %l2) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @sp(%ctx) : (!llvm.ptr) -> ()
          func.call @num(%ctx, %groups) : (!llvm.ptr, i64) -> ()
          %l3 = llvm.mlir.addressof @s_nfuncs : !llvm.ptr
          func.call @str(%ctx, %l3) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @sp(%ctx) : (!llvm.ptr) -> ()
          func.call @num(%ctx, %fns) : (!llvm.ptr, i64) -> ()
        }
        %e = arith.select %ok, %c0, %c : i64
        scf.yield %e : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rp : i64
    }
    return %r : i64
  }

  // " <id>" for each of the first n u16 ids.
  func.func private @pc_ids(%ctx: !llvm.ptr, %ids: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v16 = llvm.load %p : !llvm.ptr -> i16
      %v = arith.extui %v16 : i16 to i64
      func.call @sp(%ctx) : (!llvm.ptr) -> ()
      func.call @num(%ctx, %v) : (!llvm.ptr, i64) -> ()
    }
    return
  }
  // Describes function f into fd unless f is 0xFFFFFFFF (none): 0 | err.
  func.func private @pc_fdesc(%f: i64, %fd: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %nofn = arith.constant 4294967295 : i64
    %none = arith.cmpi eq, %f, %nofn : i64
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %e = llvm.call @scmi_pinctrl_describe(%f, %c2, %fd) : (i64, i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    }
    return %r : i64
  }
  // " function <name>" of function f described in fd, or " function none".
  func.func private @pc_func(%ctx: !llvm.ptr, %f: i64, %fd: !llvm.ptr) {
    %nofn = arith.constant 4294967295 : i64
    %l = llvm.mlir.addressof @s_pfunction : !llvm.ptr
    func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
    %none = arith.cmpi eq, %f, %nofn : i64
    scf.if %none {
      %n = llvm.mlir.addressof @s_pnone : !llvm.ptr
      func.call @str(%ctx, %n) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %np = layout.addr %fd, @scmi_pinctrl_desc::@name : !llvm.ptr
      func.call @str(%ctx, %np) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }
  // "<label><id> <name>" of a described pin, group or function.
  func.func private @pc_head(%ctx: !llvm.ptr, %label: !llvm.ptr, %id: i64, %d: !llvm.ptr) {
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %id) : (!llvm.ptr, i64) -> ()
    func.call @sp(%ctx) : (!llvm.ptr) -> ()
    %np = layout.addr %d, @scmi_pinctrl_desc::@name : !llvm.ptr
    func.call @str(%ctx, %np) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // pin <id> <name> function <name|none> {<type> <value>}...
  func.func private @show_pin(%ctx: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %nofn = arith.constant 4294967295 : i64
    %dsz = layout.size @scmi_pinctrl_desc
    %psz = layout.size @scmi_pair_p
    %d = llvm.alloca %dsz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %fd = llvm.alloca %dsz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %cb = arith.muli %c24, %psz : i64
    %cf = llvm.alloca %cb x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %fp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %nofn, %fp : i64, !llvm.ptr
    %e1 = llvm.call @scmi_pinctrl_describe(%id, %c0, %d) : (i64, i64, !llvm.ptr) -> i64
    %n = llvm.call @scmi_pinctrl_settings(%id, %c0, %cf, %c24, %fp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %f = llvm.load %fp : !llvm.ptr -> i64
    %e2 = func.call @pc_fdesc(%f, %fd) : (i64, !llvm.ptr) -> i64
    %ea = func.call @err2(%e1, %n) : (i64, i64) -> i64
    %e = func.call @err2(%ea, %e2) : (i64, i64) -> i64
    %fine = arith.cmpi eq, %e, %c0 : i64
    scf.if %fine {
      %l = llvm.mlir.addressof @s_pin : !llvm.ptr
      func.call @pc_head(%ctx, %l, %id, %d) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @pc_func(%ctx, %f, %fd) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      %shown = arith.minui %n, %c24 : i64
      %wc = llvm.mlir.addressof @w_pincfg : !llvm.ptr
      scf.for %i = %c0 to %shown step %c1 : i64 {
        %o = arith.muli %i, %psz : i64
        %ep = llvm.getelementptr %cf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %t32 = layout.load %ep, @scmi_pair_p::@a : !llvm.ptr -> i32
        %v32 = layout.load %ep, @scmi_pair_p::@b : !llvm.ptr -> i32
        %t = arith.extui %t32 : i32 to i64
        %v = arith.extui %v32 : i32 to i64
        func.call @sp(%ctx) : (!llvm.ptr) -> ()
        %named = arith.cmpi ule, %t, %c20 : i64
        scf.if %named {
          %tn = func.call @sh_word_nth(%wc, %t) : (!llvm.ptr, i64) -> !llvm.ptr
          func.call @str(%ctx, %tn) : (!llvm.ptr, !llvm.ptr) -> ()
        } else {
          func.call @num(%ctx, %t) : (!llvm.ptr, i64) -> ()
        }
        func.call @sp(%ctx) : (!llvm.ptr) -> ()
        func.call @num(%ctx, %v) : (!llvm.ptr, i64) -> ()
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %e : i64
  }

  // group <id> <name> pins <id>... function <name|none>
  func.func private @show_group(%ctx: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %nofn = arith.constant 4294967295 : i64
    %dsz = layout.size @scmi_pinctrl_desc
    %psz = layout.size @scmi_pair_p
    %d = llvm.alloca %dsz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %fd = llvm.alloca %dsz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %ids = llvm.alloca %c128 x i8 {alignment = 2 : i64} : (i64) -> !llvm.ptr
    %cf = llvm.alloca %psz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %fp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %nofn, %fp : i64, !llvm.ptr
    %e1 = llvm.call @scmi_pinctrl_describe(%id, %c1, %d) : (i64, i64, !llvm.ptr) -> i64
    %cnt = llvm.call @scmi_pinctrl_list(%id, %c1, %ids, %c64) : (i64, i64, !llvm.ptr, i64) -> i64
    %n = llvm.call @scmi_pinctrl_settings(%id, %c1, %cf, %c0, %fp) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %f = llvm.load %fp : !llvm.ptr -> i64
    %e2 = func.call @pc_fdesc(%f, %fd) : (i64, !llvm.ptr) -> i64
    %ea = func.call @err2(%e1, %cnt) : (i64, i64) -> i64
    %eb = func.call @err2(%n, %e2) : (i64, i64) -> i64
    %e = func.call @err2(%ea, %eb) : (i64, i64) -> i64
    %fine = arith.cmpi eq, %e, %c0 : i64
    scf.if %fine {
      %l = llvm.mlir.addressof @s_group : !llvm.ptr
      func.call @pc_head(%ctx, %l, %id, %d) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
      %lp = llvm.mlir.addressof @s_npins : !llvm.ptr
      func.call @str(%ctx, %lp) : (!llvm.ptr, !llvm.ptr) -> ()
      %shown = arith.minui %cnt, %c64 : i64
      func.call @pc_ids(%ctx, %ids, %shown) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @pc_func(%ctx, %f, %fd) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %e : i64
  }

  // function <id> <name>[ gpio] pins|groups <id>...
  func.func private @show_function(%ctx: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %dsz = layout.size @scmi_pinctrl_desc
    %d = llvm.alloca %dsz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %ids = llvm.alloca %c128 x i8 {alignment = 2 : i64} : (i64) -> !llvm.ptr
    %e1 = llvm.call @scmi_pinctrl_describe(%id, %c2, %d) : (i64, i64, !llvm.ptr) -> i64
    %cnt = llvm.call @scmi_pinctrl_list(%id, %c2, %ids, %c64) : (i64, i64, !llvm.ptr, i64) -> i64
    %e = func.call @err2(%e1, %cnt) : (i64, i64) -> i64
    %fine = arith.cmpi eq, %e, %c0 : i64
    scf.if %fine {
      %l = llvm.mlir.addressof @s_function : !llvm.ptr
      func.call @pc_head(%ctx, %l, %id, %d) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
      %a32 = layout.load %d, @scmi_pinctrl_desc::@attributes : !llvm.ptr -> i32
      %a = arith.extui %a32 : i32 to i64
      %g0 = arith.shrui %a, %c17 : i64
      %gb = arith.andi %g0, %c1 : i64
      %gpio = arith.cmpi ne, %gb, %c0 : i64
      scf.if %gpio {
        %lg = llvm.mlir.addressof @s_pgpio : !llvm.ptr
        func.call @str(%ctx, %lg) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %p0 = arith.shrui %a, %c16 : i64
      %pb = arith.andi %p0, %c1 : i64
      %pinonly = arith.cmpi ne, %pb, %c0 : i64
      %lp = llvm.mlir.addressof @s_npins : !llvm.ptr
      %lgr = llvm.mlir.addressof @s_ngroups : !llvm.ptr
      %lk = llvm.select %pinonly, %lp, %lgr : i1, !llvm.ptr
      func.call @str(%ctx, %lk) : (!llvm.ptr, !llvm.ptr) -> ()
      %shown = arith.minui %cnt, %c64 : i64
      func.call @pc_ids(%ctx, %ids, %shown) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %e : i64
  }

  // pins: every pin, group and function (PROTOCOL_ATTRIBUTES counts).
  func.func private @scmi_pins(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %m16 = arith.constant 65535 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %c = llvm.call @scmi_pinctrl_counts() : () -> i64
    %bad = arith.cmpi slt, %c, %c0 : i64
    %e = scf.if %bad -> (i64) {
      scf.yield %c : i64
    } else {
      %pins = arith.andi %c, %m16 : i64
      %g0 = arith.shrui %c, %c16 : i64
      %groups = arith.andi %g0, %m16 : i64
      %fns = arith.shrui %c, %c32 : i64
      %e1 = scf.for %i = %c0 to %pins step %c1 iter_args(%f = %c0) -> (i64) : i64 {
        %v = func.call @show_pin(%ctx, %i) : (!llvm.ptr, i64) -> i64
        %f1 = func.call @err2(%f, %v) : (i64, i64) -> i64
        scf.yield %f1 : i64
      }
      %e2 = scf.for %i = %c0 to %groups step %c1 iter_args(%f = %e1) -> (i64) : i64 {
        %v = func.call @show_group(%ctx, %i) : (!llvm.ptr, i64) -> i64
        %f1 = func.call @err2(%f, %v) : (i64, i64) -> i64
        scf.yield %f1 : i64
      }
      %e3 = scf.for %i = %c0 to %fns step %c1 iter_args(%f = %e2) -> (i64) : i64 {
        %v = func.call @show_function(%ctx, %i) : (!llvm.ptr, i64) -> i64
        %f1 = func.call @err2(%f, %v) : (i64, i64) -> i64
        scf.yield %f1 : i64
      }
      scf.yield %e3 : i64
    }
    %r = func.call @check(%ctx, %name, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // "pin <id> requested|released", or the failure.
  func.func private @pc_done(%ctx: !llvm.ptr, %id: i64, %err: i64, %what: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %bad = arith.cmpi slt, %err, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = func.call @fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %l = llvm.mlir.addressof @s_pin : !llvm.ptr
      func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %id) : (!llvm.ptr, i64) -> ()
      func.call @str(%ctx, %what) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // pin set <pin> <config|function> <value|none> | pin <request|release>
  // <pin>: PINCTRL_SETTINGS_CONFIGURE of one config type or the function
  // selection, PINCTRL_REQUEST, PINCTRL_RELEASE.
  func.func private @scmi_pin_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c21 = arith.constant 21 : i64
    %m1 = arith.constant -1 : i64
    %nofn = arith.constant 4294967295 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %wo = llvm.mlir.addressof @w_pinop : !llvm.ptr
    %op = func.call @sh_arg_word(%ctx, %c2, %wo) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %id:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %a4 = arith.cmpi eq, %argc, %c4 : i64
    %a6 = arith.cmpi eq, %argc, %c6 : i64
    %idok = arith.cmpi eq, %id#1, %c0 : i64
    %isset = arith.cmpi eq, %op, %c0 : i64
    %isreq = arith.cmpi eq, %op, %c1 : i64
    %isrel = arith.cmpi eq, %op, %c2 : i64
    %t0 = arith.andi %isset, %a6 : i1
    %t1 = arith.andi %isreq, %a4 : i1
    %t2 = arith.andi %isrel, %a4 : i1
    // 0 set, 1 request, 2 release, -1 usage
    %s2 = arith.select %t2, %c2, %m1 : i64
    %s1 = arith.select %t1, %c1, %s2 : i64
    %s0 = arith.select %t0, %c0, %s1 : i64
    %sel = arith.select %idok, %s0, %m1 : i64
    %ki = arith.index_cast %sel : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %wc = llvm.mlir.addressof @w_pincfg : !llvm.ptr
      %cfg = func.call @sh_arg_word(%ctx, %c4, %wc) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %v:2 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
      %sn = llvm.mlir.addressof @s_pnone : !llvm.ptr
      %isnone = llvm.call @sh_arg_is(%ctx, %c5, %sn) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %known = arith.cmpi sge, %cfg, %c0 : i64
      %isfn = arith.cmpi eq, %cfg, %c21 : i64
      %vok = arith.cmpi eq, %v#1, %c0 : i64
      %fnone = arith.andi %isfn, %isnone : i1
      %valok = arith.ori %vok, %fnone : i1
      %go = arith.andi %known, %valok : i1
      %x = scf.if %go -> (i64) {
        %psz = layout.size @scmi_pair_p
        %pair = llvm.alloca %psz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
        %t32 = arith.trunci %cfg : i64 to i32
        %v32 = arith.trunci %v#0 : i64 to i32
        layout.store %t32, %pair, @scmi_pair_p::@a : i32, !llvm.ptr
        layout.store %v32, %pair, @scmi_pair_p::@b : i32, !llvm.ptr
        %fsel = arith.select %fnone, %nofn, %v#0 : i64
        %func = arith.select %isfn, %fsel, %m1 : i64
        %n = arith.select %isfn, %c0, %c1 : i64
        %e = llvm.call @scmi_pinctrl_configure(%id#0, %c0, %func, %pair, %n) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        %bad = arith.cmpi slt, %e, %c0 : i64
        %y = scf.if %bad -> (i64) {
          %f = func.call @fail(%ctx, %name, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %s = func.call @show_pin(%ctx, %id#0) : (!llvm.ptr, i64) -> i64
          %c = func.call @check(%ctx, %name, %s) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %c : i64
        }
        scf.yield %y : i64
      } else {
        %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
        %y = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    case 1 {
      %e = llvm.call @scmi_pinctrl_request(%id#0, %c0) : (i64, i64) -> i64
      %l = llvm.mlir.addressof @s_requested : !llvm.ptr
      %x = func.call @pc_done(%ctx, %id#0, %e, %l) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 2 {
      %e = llvm.call @scmi_pinctrl_release(%id#0, %c0) : (i64, i64) -> i64
      %l = llvm.mlir.addressof @s_released : !llvm.ptr
      %x = func.call @pc_done(%ctx, %id#0, %e, %l) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    default {
      %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_scmi(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %w = llvm.mlir.addressof @w_scmi : !llvm.ptr
    %a = llvm.mlir.addressof @a_scmi : !llvm.ptr
    %k = func.call @sh_arg_word(%ctx, %c1, %w) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = func.call @sh_arg_shape(%ctx, %k, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r = scf.if %ok -> (i64) {
      %present = llvm.call @scmi_present() : () -> i1
      %rr = scf.if %present -> (i64) {
        %ki = arith.index_cast %k : i64 to index
        %x = scf.index_switch %ki -> i64
        case 0 {
          %v = func.call @scmi_info(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 1 {
          %v = func.call @scmi_sensors(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 2 {
          %v = func.call @scmi_sensor_cmd(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 3 {
          %v = func.call @scmi_trip(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 4 {
          %v = func.call @scmi_power(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 5 {
          %v = func.call @scmi_wait(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 6 {
          %v = func.call @scmi_clock_cmd(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 7 {
          %v = func.call @scmi_perf_cmd(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 8 {
          %v = func.call @scmi_reset_cmd(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 9 {
          %v = func.call @scmi_voltage_cmd(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 10 {
          %v = func.call @scmi_powercap_cmd(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        case 11 {
          %v = func.call @scmi_pins(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        default {
          %v = func.call @scmi_pin_cmd(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        }
        scf.yield %x : i64
      } else {
        %f = func.call @fail(%ctx, %name, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %rr : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- nsm --------------------------------------------------------------===//

  llvm.func @vnsm_call(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @vnsm_describe_nsm(!llvm.ptr, i64) -> i64
  llvm.func @vnsm_describe_pcr(!llvm.ptr, i64, i64) -> i64
  llvm.func @vnsm_get_random(!llvm.ptr, i64) -> i64
  llvm.func @vnsm_lock_pcr(!llvm.ptr, i64, i64) -> i64
  llvm.func @vnsm_lock_pcrs(!llvm.ptr, i64, i64) -> i64
  llvm.func @vnsm_parse_error(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @vnsm_parse_getrandom(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @vnsm_attestation(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @vnsm_extend_pcr(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @vnsm_parse_bytes(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  llvm.mlir.global internal constant @nsm_k_attest("Attestation")
  llvm.mlir.global internal constant @nsm_k_document("document")
  llvm.mlir.global internal constant @nsm_k_extend("ExtendPCR")
  llvm.mlir.global internal constant @nsm_k_data("data")
  llvm.mlir.global internal constant @nsm_s_doc("attestation document \00")
  llvm.mlir.global internal constant @nsm_s_sha(" bytes sha256 \00")
  llvm.mlir.global internal constant @nsm_s_pcr("pcr \00")
  // errno of each vnsm_parse_error code: InvalidArgument, InvalidIndex
  // -EINVAL; InvalidResponse, InternalError -EIO; ReadOnlyIndex -EACCES;
  // InvalidOperation -EPERM; BufferTooSmall -ENOSPC; InputTooLarge -E2BIG.
  llvm.mlir.global internal constant @nsm_errnos(dense<[-5, -22, -22, -5, -13, -1, -28, -7, -5]> : tensor<9xi64>) : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @s_false("false\00")
  llvm.mlir.global internal constant @s_true("true\00")
  llvm.mlir.global internal constant @s_null("null\00")
  llvm.mlir.global internal constant @s_undef("undefined\00")
  llvm.mlir.global internal constant @s_simple("simple(\00")
  llvm.mlir.global internal constant @s_float("float(0x\00")
  llvm.mlir.global internal constant @s_hq("h'\00")
  llvm.mlir.global internal constant @s_u00("\\u00\00")
  // -1 - (2^64 - 1)
  llvm.mlir.global internal constant @s_negmax("-18446744073709551616\00")

  // Head length of initial byte ib (1, 2, 3, 5, 9), -1 for additional
  // information 28..31 (reserved, indefinite length).
  func.func private @cbor_hlen(%ai: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %cm1 = arith.constant -1 : i64
    %small = arith.cmpi ult, %ai, %c24 : i64
    %is24 = arith.cmpi eq, %ai, %c24 : i64
    %is25 = arith.cmpi eq, %ai, %c25 : i64
    %is26 = arith.cmpi eq, %ai, %c26 : i64
    %is27 = arith.cmpi eq, %ai, %c27 : i64
    %a = arith.select %is27, %c9, %cm1 : i64
    %b = arith.select %is26, %c5, %a : i64
    %c = arith.select %is25, %c3, %b : i64
    %d = arith.select %is24, %c2, %c : i64
    %r = arith.select %small, %c1, %d : i64
    return %r : i64
  }

  // Argument of the head at p with additional information ai (head length
  // checked by the caller).
  func.func private @cbor_arg(%p: !llvm.ptr, %ai: i64) -> i64 {
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %small = arith.cmpi ult, %ai, %c24 : i64
    %r = scf.if %small -> (i64) {
      scf.yield %ai : i64
    } else {
      %ap = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %is24 = arith.cmpi eq, %ai, %c24 : i64
      %v = scf.if %is24 -> (i64) {
        %b = llvm.load %ap : !llvm.ptr -> i8
        %x = arith.extui %b : i8 to i64
        scf.yield %x : i64
      } else {
        %is25 = arith.cmpi eq, %ai, %c25 : i64
        %v2 = scf.if %is25 -> (i64) {
          %x = func.call @be16_ld(%ap) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          %is26 = arith.cmpi eq, %ai, %c26 : i64
          %v3 = scf.if %is26 -> (i64) {
            %x = func.call @be32_ld(%ap) : (!llvm.ptr) -> i64
            scf.yield %x : i64
          } else {
            %x = func.call @be64_ld(%ap) : (!llvm.ptr) -> i64
            scf.yield %x : i64
          }
          scf.yield %v3 : i64
        }
        scf.yield %v2 : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  // A text string's n bytes as a JSON string literal: '"' and '\' escaped
  // with a backslash, control characters as \u00XX.
  func.func private @cbor_text(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c127 = arith.constant 127 : i64
    %quote = arith.constant 34 : i8
    %bsl = arith.constant 92 : i8
    func.call @chr(%ctx, %quote) : (!llvm.ptr, i8) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %b = func.call @load_u8(%p, %i) : (!llvm.ptr, i64) -> i64
      %b8 = arith.trunci %b : i64 to i8
      %q = arith.cmpi eq, %b8, %quote : i8
      %s = arith.cmpi eq, %b8, %bsl : i8
      %esc = arith.ori %q, %s : i1
      %ctl0 = arith.cmpi ult, %b, %c32 : i64
      %del = arith.cmpi eq, %b, %c127 : i64
      %ctl = arith.ori %ctl0, %del : i1
      scf.if %ctl {
        %u = llvm.mlir.addressof @s_u00 : !llvm.ptr
        func.call @str(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @byte(%ctx, %b) : (!llvm.ptr, i64) -> ()
      } else {
        scf.if %esc {
          func.call @chr(%ctx, %bsl) : (!llvm.ptr, i8) -> ()
        }
        func.call @chr(%ctx, %b8) : (!llvm.ptr, i8) -> ()
      }
    }
    func.call @chr(%ctx, %quote) : (!llvm.ptr, i8) -> ()
    return
  }

  // The first data item of buf[0, n) in diagnostic notation, then a
  // newline: 0, or -EPROTO when it is malformed, truncated or nested deeper
  // than 16.  Stack slot d: container kind (0 array, 1 map, 2 tag), items
  // left, items printed.
  func.func private @cbor_diag(%ctx: !llvm.ptr, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c25 = arith.constant 25 : i64
    %c31 = arith.constant 31 : i64
    %c48 = arith.constant 48 : i64
    %eproto = arith.constant -71 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %lbr = arith.constant 91 : i8
    %rbr = arith.constant 93 : i8
    %lcb = arith.constant 123 : i8
    %rcb = arith.constant 125 : i8
    %lpar = arith.constant 40 : i8
    %rpar = arith.constant 41 : i8
    %apos = arith.constant 39 : i8
    %minus = arith.constant 45 : i8
    %stack = llvm.alloca %c48 x i64 : (i64) -> !llvm.ptr
    %res:4 = scf.while (%pos = %c0, %depth = %c0, %err = %c0, %done = %false) : (i64, i64, i64, i1) -> (i64, i64, i64, i1) {
      %clean = arith.cmpi eq, %err, %c0 : i64
      %open = arith.xori %done, %true : i1
      %go = arith.andi %clean, %open : i1
      scf.condition(%go) %pos, %depth, %err, %done : i64, i64, i64, i1
    } do {
    ^bb0(%p0: i64, %d0: i64, %e0: i64, %f0: i1):
      // Separator inside the enclosing container.
      %nested = arith.cmpi ugt, %d0, %c0 : i64
      scf.if %nested {
        %top = arith.subi %d0, %c1 : i64
        %b = arith.muli %top, %c3 : i64
        %kp = llvm.getelementptr %stack[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ip = llvm.getelementptr %kp[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %kind = llvm.load %kp : !llvm.ptr -> i64
        %idx = llvm.load %ip : !llvm.ptr -> i64
        %later = arith.cmpi ugt, %idx, %c0 : i64
        %odd0 = arith.andi %idx, %c1 : i64
        %odd = arith.cmpi ne, %odd0, %c0 : i64
        %isarr = arith.cmpi eq, %kind, %c0 : i64
        %ismap = arith.cmpi eq, %kind, %c1 : i64
        %value = arith.andi %ismap, %odd : i1
        %coll = arith.ori %isarr, %ismap : i1
        %c00 = arith.andi %coll, %later : i1
        %notval = arith.xori %value, %true : i1
        %comma = arith.andi %c00, %notval : i1
        scf.if %value {
          %s = llvm.mlir.addressof @s_colon : !llvm.ptr
          func.call @str(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        scf.if %comma {
          %s = llvm.mlir.addressof @s_sep : !llvm.ptr
          func.call @str(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      }
      %have = arith.cmpi ult, %p0, %n : i64
      %ib = scf.if %have -> (i64) {
        %x = func.call @load_u8(%buf, %p0) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %major = arith.shrui %ib, %c5 : i64
      %ai = arith.andi %ib, %c31 : i64
      %hl = func.call @cbor_hlen(%ai) : (i64) -> i64
      %hlok = arith.cmpi sgt, %hl, %c0 : i64
      %hend = arith.addi %p0, %hl : i64
      %fits = arith.cmpi ule, %hend, %n : i64
      %h0 = arith.andi %have, %hlok : i1
      %headok = arith.andi %h0, %fits : i1
      // (next position, new depth, error, item complete)
      %st:4 = scf.if %headok -> (i64, i64, i64, i1) {
        %hp = llvm.getelementptr %buf[%p0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %arg = func.call @cbor_arg(%hp, %ai) : (!llvm.ptr, i64) -> i64
        %left = arith.subi %n, %hend : i64
        // Strings need arg bytes, containers at least one byte per item.
        %room = arith.cmpi ule, %arg, %left : i64
        %deep = arith.cmpi uge, %d0, %c16 : i64
        %mi = arith.index_cast %major : i64 to index
        %o:4 = scf.index_switch %mi -> i64, i64, i64, i1
        case 0 {
          func.call @num(%ctx, %arg) : (!llvm.ptr, i64) -> ()
          scf.yield %hend, %d0, %c0, %true : i64, i64, i64, i1
        }
        case 1 {
          // -1 - arg
          %max = arith.cmpi eq, %arg, %cm1 : i64
          scf.if %max {
            %s = llvm.mlir.addressof @s_negmax : !llvm.ptr
            func.call @str(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> ()
          } else {
            func.call @chr(%ctx, %minus) : (!llvm.ptr, i8) -> ()
            %m = arith.addi %arg, %c1 : i64
            func.call @num(%ctx, %m) : (!llvm.ptr, i64) -> ()
          }
          scf.yield %hend, %d0, %c0, %true : i64, i64, i64, i1
        }
        case 2 {
          %x:2 = scf.if %room -> (i64, i64) {
            %hq = llvm.mlir.addressof @s_hq : !llvm.ptr
            func.call @str(%ctx, %hq) : (!llvm.ptr, !llvm.ptr) -> ()
            %dp = llvm.getelementptr %buf[%hend] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %c1b = arith.constant 1 : i64
            scf.for %i = %c0 to %arg step %c1b : i64 {
              %b = func.call @load_u8(%dp, %i) : (!llvm.ptr, i64) -> i64
              func.call @byte(%ctx, %b) : (!llvm.ptr, i64) -> ()
            }
            func.call @chr(%ctx, %apos) : (!llvm.ptr, i8) -> ()
            %e = arith.addi %hend, %arg : i64
            scf.yield %e, %c0 : i64, i64
          } else {
            scf.yield %hend, %eproto : i64, i64
          }
          scf.yield %x#0, %d0, %x#1, %true : i64, i64, i64, i1
        }
        case 3 {
          %x:2 = scf.if %room -> (i64, i64) {
            %dp = llvm.getelementptr %buf[%hend] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            func.call @cbor_text(%ctx, %dp, %arg) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            %e = arith.addi %hend, %arg : i64
            scf.yield %e, %c0 : i64, i64
          } else {
            scf.yield %hend, %eproto : i64, i64
          }
          scf.yield %x#0, %d0, %x#1, %true : i64, i64, i64, i1
        }
        case 7 {
          %isf = arith.cmpi eq, %ai, %c20 : i64
          %ist = arith.cmpi eq, %ai, %c21 : i64
          %isn = arith.cmpi eq, %ai, %c22 : i64
          %isu = arith.cmpi eq, %ai, %c23 : i64
          %isfl = arith.cmpi uge, %ai, %c25 : i64
          %sf = llvm.mlir.addressof @s_false : !llvm.ptr
          %stt = llvm.mlir.addressof @s_true : !llvm.ptr
          %sn = llvm.mlir.addressof @s_null : !llvm.ptr
          %su = llvm.mlir.addressof @s_undef : !llvm.ptr
          %ssimple = llvm.mlir.addressof @s_simple : !llvm.ptr
          %sfloat = llvm.mlir.addressof @s_float : !llvm.ptr
          %named0 = arith.ori %isf, %ist : i1
          %named1 = arith.ori %isn, %isu : i1
          %named = arith.ori %named0, %named1 : i1
          scf.if %named {
            %a = llvm.select %isu, %su, %sn : i1, !llvm.ptr
            %b = llvm.select %ist, %stt, %a : i1, !llvm.ptr
            %c = llvm.select %isf, %sf, %b : i1, !llvm.ptr
            func.call @str(%ctx, %c) : (!llvm.ptr, !llvm.ptr) -> ()
          } else {
            %pre = llvm.select %isfl, %sfloat, %ssimple : i1, !llvm.ptr
            func.call @str(%ctx, %pre) : (!llvm.ptr, !llvm.ptr) -> ()
            scf.if %isfl {
              %r = llvm.call @sh_puthex(%ctx, %arg) : (!llvm.ptr, i64) -> i64
            } else {
              func.call @num(%ctx, %arg) : (!llvm.ptr, i64) -> ()
            }
            func.call @chr(%ctx, %rpar) : (!llvm.ptr, i8) -> ()
          }
          scf.yield %hend, %d0, %c0, %true : i64, i64, i64, i1
        }
        default {
          // 4 array, 5 map, 6 tag: open a container.
          %isarr = arith.cmpi eq, %major, %c4 : i64
          %ismap = arith.cmpi eq, %major, %c5 : i64
          %istag = arith.cmpi eq, %major, %c6 : i64
          %opener = arith.select %ismap, %lcb, %lbr : i8
          %closer = arith.select %ismap, %rcb, %rbr : i8
          scf.if %istag {
            func.call @num(%ctx, %arg) : (!llvm.ptr, i64) -> ()
            func.call @chr(%ctx, %lpar) : (!llvm.ptr, i8) -> ()
          } else {
            func.call @chr(%ctx, %opener) : (!llvm.ptr, i8) -> ()
          }
          %twice = arith.addi %arg, %arg : i64
          %items0 = arith.select %ismap, %twice, %arg : i64
          %items = arith.select %istag, %c1, %items0 : i64
          %empty = arith.cmpi eq, %items, %c0 : i64
          %roomok = arith.ori %room, %istag : i1
          %nodeep = arith.xori %deep, %true : i1
          %okc = arith.andi %roomok, %nodeep : i1
          %x:4 = scf.if %empty -> (i64, i64, i64, i1) {
            func.call @chr(%ctx, %closer) : (!llvm.ptr, i8) -> ()
            scf.yield %hend, %d0, %c0, %true : i64, i64, i64, i1
          } else {
            %y:4 = scf.if %okc -> (i64, i64, i64, i1) {
              %b = arith.muli %d0, %c3 : i64
              %kp = llvm.getelementptr %stack[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %rp = llvm.getelementptr %kp[1] : (!llvm.ptr) -> !llvm.ptr, i64
              %ip = llvm.getelementptr %kp[2] : (!llvm.ptr) -> !llvm.ptr, i64
              %k1 = arith.select %ismap, %c1, %c0 : i64
              %kind = arith.select %istag, %c2, %k1 : i64
              llvm.store %kind, %kp : i64, !llvm.ptr
              llvm.store %items, %rp : i64, !llvm.ptr
              llvm.store %c0, %ip : i64, !llvm.ptr
              %d1 = arith.addi %d0, %c1 : i64
              scf.yield %hend, %d1, %c0, %false : i64, i64, i64, i1
            } else {
              scf.yield %hend, %d0, %eproto, %false : i64, i64, i64, i1
            }
            scf.yield %y#0, %y#1, %y#2, %y#3 : i64, i64, i64, i1
          }
          scf.yield %x#0, %x#1, %x#2, %x#3 : i64, i64, i64, i1
        }
        scf.yield %o#0, %o#1, %o#2, %o#3 : i64, i64, i64, i1
      } else {
        scf.yield %p0, %d0, %eproto, %false : i64, i64, i64, i1
      }
      // A complete item counts in its container; finished containers close.
      %complete0 = arith.cmpi eq, %st#2, %c0 : i64
      %complete = arith.andi %complete0, %st#3 : i1
      %dfin = scf.if %complete -> (i64) {
        %d = scf.while (%d = %st#1) : (i64) -> i64 {
          %some = arith.cmpi ugt, %d, %c0 : i64
          %closed = scf.if %some -> (i1) {
            %top = arith.subi %d, %c1 : i64
            %b = arith.muli %top, %c3 : i64
            %kp = llvm.getelementptr %stack[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %rp = llvm.getelementptr %kp[1] : (!llvm.ptr) -> !llvm.ptr, i64
            %ip = llvm.getelementptr %kp[2] : (!llvm.ptr) -> !llvm.ptr, i64
            %rem = llvm.load %rp : !llvm.ptr -> i64
            %idx = llvm.load %ip : !llvm.ptr -> i64
            %rem1 = arith.subi %rem, %c1 : i64
            %idx1 = arith.addi %idx, %c1 : i64
            llvm.store %rem1, %rp : i64, !llvm.ptr
            llvm.store %idx1, %ip : i64, !llvm.ptr
            %fin = arith.cmpi eq, %rem1, %c0 : i64
            scf.if %fin {
              %kind = llvm.load %kp : !llvm.ptr -> i64
              %ismap = arith.cmpi eq, %kind, %c1 : i64
              %istag = arith.cmpi eq, %kind, %c2 : i64
              %cl0 = arith.select %ismap, %rcb, %rbr : i8
              %cl = arith.select %istag, %rpar, %cl0 : i8
              func.call @chr(%ctx, %cl) : (!llvm.ptr, i8) -> ()
            }
            scf.yield %fin : i1
          } else {
            scf.yield %false : i1
          }
          scf.condition(%closed) %d : i64
        } do {
        ^bb0(%dd: i64):
          %d2 = arith.subi %dd, %c1 : i64
          scf.yield %d2 : i64
        }
        scf.yield %d : i64
      } else {
        scf.yield %st#1 : i64
      }
      %top = arith.cmpi eq, %dfin, %c0 : i64
      %fin = arith.andi %complete, %top : i1
      scf.yield %st#0, %dfin, %st#2, %fin : i64, i64, i64, i1
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %res#2 : i64
  }

  // One request: the response length, or -errno (vnsm_call's, or an
  // {"Error": name} response mapped by @nsm_errnos).
  func.func private @nsm_exchange(%req: !llvm.ptr, %rlen: i64, %resp: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %encoded = arith.cmpi sgt, %rlen, %c0 : i64
    %r = scf.if %encoded -> (i64) {
      %n = llvm.call @vnsm_call(%req, %rlen, %resp, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %got = arith.cmpi sgt, %n, %c0 : i64
      %x = scf.if %got -> (i64) {
        %code = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %e = llvm.call @vnsm_parse_error(%resp, %n, %code) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %iserr = arith.cmpi eq, %e, %c0 : i64
        %y = scf.if %iserr -> (i64) {
          %k = llvm.load %code : !llvm.ptr -> i64
          %tbl = llvm.mlir.addressof @nsm_errnos : !llvm.ptr
          %p = llvm.getelementptr %tbl[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %p : !llvm.ptr -> i64
          scf.yield %v : i64
        } else {
          scf.yield %n : i64
        }
        scf.yield %y : i64
      } else {
        %eio = arith.constant -5 : i64
        %z = arith.cmpi eq, %n, %c0 : i64
        %v = arith.select %z, %eio, %n : i64
        scf.yield %v : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // random [n]: n (1..4096, default 32) bytes from GetRandom responses.
  func.func private @nsm_random(%ctx: !llvm.ptr, %req: !llvm.ptr, %resp: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c4096 = arith.constant 4096 : i64
    %eio = arith.constant -5 : i64
    %false = arith.constant false
    %name = llvm.mlir.addressof @n_nsm : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %has = arith.cmpi ugt, %argc, %c2 : i64
    %a:2 = scf.if %has -> (i64, i64) {
      %x:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %x#1, %x#0 : i64, i64
    } else {
      scf.yield %c0, %c32 : i64, i64
    }
    %p = arith.cmpi eq, %a#0, %c0 : i64
    %nz = arith.cmpi ne, %a#1, %c0 : i64
    %le = arith.cmpi ule, %a#1, %c4096 : i64
    %v0 = arith.andi %p, %nz : i1
    %valid = arith.andi %v0, %le : i1
    %r = scf.if %valid -> (i64) {
      %out = llvm.alloca %c4096 x i8 : (i64) -> !llvm.ptr
      %dp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %dl = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %rl = llvm.call @vnsm_get_random(%req, %c64) : (!llvm.ptr, i64) -> i64
      %w:2 = scf.while (%got = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
        %short = arith.cmpi ult, %got, %a#1 : i64
        %clean = arith.cmpi eq, %err, %c0 : i64
        %go = arith.andi %short, %clean : i1
        scf.condition(%go) %got, %err : i64, i64
      } do {
      ^bb0(%g0: i64, %e0: i64):
        %n = func.call @nsm_exchange(%req, %rl, %resp, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi sgt, %n, %c0 : i64
        %s:2 = scf.if %ok -> (i64, i64) {
          %pr = llvm.call @vnsm_parse_getrandom(%resp, %n, %dp, %dl) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
          %prok = arith.cmpi eq, %pr, %c0 : i64
          %len = llvm.load %dl : !llvm.ptr -> i64
          %some = arith.cmpi ne, %len, %c0 : i64
          %good = arith.andi %prok, %some : i1
          %t:2 = scf.if %good -> (i64, i64) {
            %src = llvm.load %dp : !llvm.ptr -> !llvm.ptr
            %rest = arith.subi %a#1, %g0 : i64
            %take = arith.minui %rest, %len : i64
            %dst = llvm.getelementptr %out[%g0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %m = llvm.call @memcpy(%dst, %src, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            %g1 = arith.addi %g0, %take : i64
            scf.yield %g1, %c0 : i64, i64
          } else {
            scf.yield %g0, %eio : i64, i64
          }
          scf.yield %t#0, %t#1 : i64, i64
        } else {
          scf.yield %g0, %n : i64, i64
        }
        scf.yield %s#0, %s#1 : i64, i64
      }
      %bad = arith.cmpi ne, %w#1, %c0 : i64
      %x = scf.if %bad -> (i64) {
        %f = func.call @fail(%ctx, %name, %w#1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        func.call @hexdump(%ctx, %out, %a#1, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_nsm : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Value of hex digit b, or -1.
  func.func private @hexdigit(%b: i64) -> i64 {
    %c48 = arith.constant 48 : i64
    %c57 = arith.constant 57 : i64
    %c87 = arith.constant 87 : i64
    %c97 = arith.constant 97 : i64
    %c102 = arith.constant 102 : i64
    %c32 = arith.constant 32 : i64
    %cm1 = arith.constant -1 : i64
    %ge0 = arith.cmpi uge, %b, %c48 : i64
    %le9 = arith.cmpi ule, %b, %c57 : i64
    %dec = arith.andi %ge0, %le9 : i1
    %lower = arith.ori %b, %c32 : i64
    %gea = arith.cmpi uge, %lower, %c97 : i64
    %lef = arith.cmpi ule, %lower, %c102 : i64
    %alpha = arith.andi %gea, %lef : i1
    %dv = arith.subi %b, %c48 : i64
    %av = arith.subi %lower, %c87 : i64
    %x = arith.select %alpha, %av, %cm1 : i64
    %r = arith.select %dec, %dv, %x : i64
    return %r : i64
  }

  // Argument i as hex bytes (an optional 0x, an even number of digits) into
  // out: the byte count, or -1 for another form or more than cap bytes.
  // O(length).
  func.func private @unhex(%ctx: !llvm.ptr, %i: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c120 = arith.constant 120 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %l = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
    %two = arith.cmpi uge, %l, %c2 : i64
    %pre = scf.if %two -> (i1) {
      %b0 = func.call @load_u8(%a, %c0) : (!llvm.ptr, i64) -> i64
      %b1 = func.call @load_u8(%a, %c1) : (!llvm.ptr, i64) -> i64
      %x = arith.ori %b1, %c32 : i64
      %z = arith.cmpi eq, %b0, %c48 : i64
      %xx = arith.cmpi eq, %x, %c120 : i64
      %p = arith.andi %z, %xx : i1
      scf.yield %p : i1
    } else {
      scf.yield %false : i1
    }
    %st = arith.select %pre, %c2, %c0 : i64
    %digits = arith.subi %l, %st : i64
    %odd = arith.andi %digits, %c1 : i64
    %even = arith.cmpi eq, %odd, %c0 : i64
    %n = arith.shrui %digits, %c1 : i64
    %fits = arith.cmpi ule, %n, %cap : i64
    %ok = arith.andi %even, %fits : i1
    %r = scf.if %ok -> (i64) {
      %bad = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %false) -> (i1) : i64 {
        %k2 = arith.muli %k, %c2 : i64
        %o = arith.addi %st, %k2 : i64
        %o1 = arith.addi %o, %c1 : i64
        %hb = func.call @load_u8(%a, %o) : (!llvm.ptr, i64) -> i64
        %lb = func.call @load_u8(%a, %o1) : (!llvm.ptr, i64) -> i64
        %hi = func.call @hexdigit(%hb) : (i64) -> i64
        %lo = func.call @hexdigit(%lb) : (i64) -> i64
        %hneg = arith.cmpi slt, %hi, %c0 : i64
        %lneg = arith.cmpi slt, %lo, %c0 : i64
        %either = arith.ori %hneg, %lneg : i1
        %sh = arith.shli %hi, %c4 : i64
        %v = arith.ori %sh, %lo : i64
        %v8 = arith.trunci %v : i64 to i8
        %dp = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v8, %dp : i8, !llvm.ptr
        %acc2 = arith.ori %acc, %either : i1
        scf.yield %acc2 : i1
      }
      %v = arith.select %bad, %cm1, %n : i64
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // attest [nonce-hex]: one Attestation request; prints the COSE_Sign1
  // document's length and SHA-256.
  func.func private @nsm_attest(%ctx: !llvm.ptr, %resp: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c32 = arith.constant 32 : i64
    %c512 = arith.constant 512 : i64
    %c1024 = arith.constant 1024 : i64
    %eio = arith.constant -5 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @n_nsm : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %hasnonce = arith.cmpi ugt, %argc, %c2 : i64
    %nb = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %nl = scf.if %hasnonce -> (i64) {
      %v = func.call @unhex(%ctx, %c2, %nb, %c512) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %bad = arith.cmpi slt, %nl, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %u = llvm.mlir.addressof @sh_usage_nsm : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %nonce = arith.select %hasnonce, %nb, %null : !llvm.ptr
      %req = llvm.alloca %c1024 x i8 : (i64) -> !llvm.ptr
      %rl = llvm.call @vnsm_attestation(%req, %c1024, %null, %c0, %nonce, %nl, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %n = func.call @nsm_exchange(%req, %rl, %resp, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %got = arith.cmpi sgt, %n, %c0 : i64
      %x = scf.if %got -> (i64) {
        %dp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
        %dl = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %kn = llvm.mlir.addressof @nsm_k_attest : !llvm.ptr
        %kd = llvm.mlir.addressof @nsm_k_document : !llvm.ptr
        %pr = llvm.call @vnsm_parse_bytes(%resp, %n, %kn, %c11, %kd, %c8, %dp, %dl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
        %prok = arith.cmpi eq, %pr, %c0 : i64
        %y = scf.if %prok -> (i64) {
          %doc = llvm.load %dp : !llvm.ptr -> !llvm.ptr
          %len = llvm.load %dl : !llvm.ptr -> i64
          %dig = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
          llvm.call @sha256_digest(%dig, %doc, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %s1 = llvm.mlir.addressof @nsm_s_doc : !llvm.ptr
          func.call @str(%ctx, %s1) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %len) : (!llvm.ptr, i64) -> ()
          %s2 = llvm.mlir.addressof @nsm_s_sha : !llvm.ptr
          func.call @str(%ctx, %s2) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @hexdump(%ctx, %dig, %c32, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
          scf.yield %c0 : i64
        } else {
          %f = func.call @fail(%ctx, %name, %eio) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        scf.yield %y : i64
      } else {
        %f = func.call @fail(%ctx, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // extend <index> <hex>: one ExtendPCR request; prints the new PCR value.
  func.func private @nsm_extend(%ctx: !llvm.ptr, %resp: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c512 = arith.constant 512 : i64
    %c1024 = arith.constant 1024 : i64
    %c65536 = arith.constant 65536 : i64
    %eio = arith.constant -5 : i64
    %name = llvm.mlir.addressof @n_nsm : !llvm.ptr
    %idx:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %db = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %dlen = func.call @unhex(%ctx, %c3, %db, %c512) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %iok0 = arith.cmpi eq, %idx#1, %c0 : i64
    %iok1 = arith.cmpi ult, %idx#0, %c65536 : i64
    %iok = arith.andi %iok0, %iok1 : i1
    %dok = arith.cmpi sge, %dlen, %c0 : i64
    %ok = arith.andi %iok, %dok : i1
    %r = scf.if %ok -> (i64) {
      %req = llvm.alloca %c1024 x i8 : (i64) -> !llvm.ptr
      %rl = llvm.call @vnsm_extend_pcr(%req, %c1024, %idx#0, %db, %dlen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %n = func.call @nsm_exchange(%req, %rl, %resp, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %got = arith.cmpi sgt, %n, %c0 : i64
      %x = scf.if %got -> (i64) {
        %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
        %pl = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %kn = llvm.mlir.addressof @nsm_k_extend : !llvm.ptr
        %kd = llvm.mlir.addressof @nsm_k_data : !llvm.ptr
        %pr = llvm.call @vnsm_parse_bytes(%resp, %n, %kn, %c9, %kd, %c4, %pp, %pl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
        %prok = arith.cmpi eq, %pr, %c0 : i64
        %y = scf.if %prok -> (i64) {
          %pcr = llvm.load %pp : !llvm.ptr -> !llvm.ptr
          %len = llvm.load %pl : !llvm.ptr -> i64
          %s1 = llvm.mlir.addressof @nsm_s_pcr : !llvm.ptr
          func.call @str(%ctx, %s1) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %idx#0) : (!llvm.ptr, i64) -> ()
          func.call @sp(%ctx) : (!llvm.ptr) -> ()
          scf.for %i = %c0 to %len step %c1 : i64 {
            %b = func.call @load_u8(%pcr, %i) : (!llvm.ptr, i64) -> i64
            func.call @byte(%ctx, %b) : (!llvm.ptr, i64) -> ()
          }
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        } else {
          %f = func.call @fail(%ctx, %name, %eio) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        scf.yield %y : i64
      } else {
        %f = func.call @fail(%ctx, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %x : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_nsm : !llvm.ptr
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_nsm(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %cap = arith.constant 12288 : i64
    %name = llvm.mlir.addressof @n_nsm : !llvm.ptr
    %w = llvm.mlir.addressof @w_nsm : !llvm.ptr
    %a = llvm.mlir.addressof @a_nsm : !llvm.ptr
    %u = llvm.mlir.addressof @sh_usage_nsm : !llvm.ptr
    %k = func.call @sh_arg_word(%ctx, %c1, %w) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %shaped = func.call @sh_arg_shape(%ctx, %k, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    // pcr, lock and lockrange take a number.
    %c3 = arith.constant 3 : i64
    %ge1 = arith.cmpi sge, %k, %c1 : i64
    %le3 = arith.cmpi sle, %k, %c3 : i64
    %numbered = arith.andi %ge1, %le3 : i1
    %arg:2 = scf.if %numbered -> (i64, i64) {
      %x:2 = scf.if %shaped -> (i64, i64) {
        %y:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
        scf.yield %y#1, %y#0 : i64, i64
      } else {
        scf.yield %c0, %c0 : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %parsed = arith.cmpi eq, %arg#0, %c0 : i64
    %ok = arith.andi %shaped, %parsed : i1
    %r = scf.if %ok -> (i64) {
      %req = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
      %resp = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %ki = arith.index_cast %k : i64 to index
      %rz = llvm.mlir.zero : !llvm.ptr
      %noresp = llvm.icmp "eq" %resp, %rz : !llvm.ptr
      %x = scf.if %noresp -> (i64) {
        %enomem = arith.constant -12 : i64
        %f = func.call @fail(%ctx, %name, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %xs = scf.index_switch %ki -> i64
        case 4 {
          %v = func.call @nsm_random(%ctx, %req, %resp, %cap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %v : i64
        }
        case 5 {
          %v = func.call @nsm_attest(%ctx, %resp, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %v : i64
        }
        case 6 {
          %v = func.call @nsm_extend(%ctx, %resp, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %v : i64
        }
        default {
          %rl = scf.index_switch %ki -> i64
          case 0 {
            %v = llvm.call @vnsm_describe_nsm(%req, %c64) : (!llvm.ptr, i64) -> i64
            scf.yield %v : i64
          }
          case 1 {
            %v = llvm.call @vnsm_describe_pcr(%req, %c64, %arg#1) : (!llvm.ptr, i64, i64) -> i64
            scf.yield %v : i64
          }
          case 2 {
            %v = llvm.call @vnsm_lock_pcr(%req, %c64, %arg#1) : (!llvm.ptr, i64, i64) -> i64
            scf.yield %v : i64
          }
          default {
            %v = llvm.call @vnsm_lock_pcrs(%req, %c64, %arg#1) : (!llvm.ptr, i64, i64) -> i64
            scf.yield %v : i64
          }
          %n = func.call @nsm_exchange(%req, %rl, %resp, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %bad = arith.cmpi slt, %n, %c0 : i64
          %y = scf.if %bad -> (i64) {
            %f = func.call @fail(%ctx, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            scf.yield %f : i64
          } else {
            %d = func.call @cbor_diag(%ctx, %resp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %st = func.call @check(%ctx, %name, %d) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            scf.yield %st : i64
          }
          scf.yield %y : i64
        }
        scf.yield %xs : i64
      }
      llvm.call @free(%resp) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    } else {
      %x = func.call @usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
}
