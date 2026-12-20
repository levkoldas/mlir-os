// Device shell commands (guest/apps/commands.txt): mem, rtc, snd, input,
// gpu, vcrypto and scsi.  Each is `fn(stage context) -> status` over the
// shell's output API (apps/shell.mlir); a command whose device is absent
// fails with "<cmd>: ENODEV" (status 1).
//
//   mem [plug <addr> <blocks> | unplug <addr> <blocks> | state <addr>
//       <blocks> | unplug-all | resize | pools | check]
//       virtio-balloon (virtio/balloon.mlir): host target, `actual`, pages
//       held, negotiated features, statistics requests answered, pages
//       reported (free page reporting) and hinted (free page hinting) with
//       the hinting rounds, and a line when balloon=off stopped routine
//       activity; virtio-mem (virtio/mem.mlir): region, usable
//       size, block size, node, plugged and requested size.  The
//       subcommands send PLUG / UNPLUG / STATE / UNPLUG_ALL requests or plug
//       and unplug toward requested_size.  `check` audits the page
//       allocator's free lists (mm/phys.mlir phys_check: every block a
//       merged FREE head of its list's order, the listed pages equal to
//       each node's free count), printing the free blocks and pages walked
//       or the inconsistencies found (status 1).  `pools` prints the allocator
//       accounting (spec 33.8): the page allocator (managed and free pages,
//       MOVABLE / UNMOVABLE pageblocks, online hot blocks), every slab cache
//       holding slabs (stride, objects in use, in magazines, free slots,
//       slabs, slab and metadata bytes), the TLSF variable-size pool, the
//       scratch arenas, the per-CPU codec workspaces (lib/compress/
//       codecws.mlir: bytes cached, reuses, allocations, bytes released
//       under pressure), the meshing pool (with its frames per size
//       class, smallest first), the three lifetime groups
//       (mm/group.mlir) and the decoded image cache with its reclamation
//       domain (entries, bytes, hits, misses, evictions; nodes retired and
//       freed, era).
//   rtc [alarm <seconds> | alarm off]
//       every virtio-rtc clock with its type and reading (MONOTONIC in
//       seconds, the others as civil UTC time through lib/time's tz_local
//       and time_fmt), the wall clock marked, and the alarm.  `alarm
//       <seconds>` sets the alarm that far ahead of the wall clock and waits
//       for its callback (1 ms polls; disabled again when it has not fired a
//       second after its time), printing how late the callback ran.
//   snd [rec <seconds> | ctl [<id> <value>... | <id> tlv]]
//       virtio-sound configuration, PCM_INFO of every stream, JACK_INFO
//       with the jack state, CHMAP_INFO, the control elements and the
//       event counters.  `rec` captures 1..10 s of S16 stereo at 48 kHz,
//       encodes it as RIFF/WAVE (media/codec/wav.mlir) and stores it as a
//       new object of the default object store, committed.  `ctl` lists
//       the control elements (VIRTIO_SND_F_CTLS): "ctl <id>: <name>,
//       <type>, <role>, access <rights>[, range <min>..<max>/<step> |
//       , items <a>|<b>...], value <members>" (enumerated members as
//       "<index> (<item>)", bytes in hex); `ctl <id> <value>...` writes one
//       value per member (or one for all) and prints the control again;
//       `ctl <id> tlv` prints the control's TLV data as hex words.
//   input [state | watch|keys [count] [seconds] | led <dev> <led> on|off |
//          pointer]
//       every virtio-input device: name, serial, keyboard / LEDs / absolute
//       pointer with its ABS_X and ABS_Y ranges / mouse, ID_DEVIDS
//       (bustype:vendor:product:version) and PROP_BITS.  `state` prints
//       each device's evdev state (io/uidev.mlir: frames applied and lost,
//       held keys and buttons, ABS_X / ABS_Y values, REL_X, REL_Y,
//       REL_WHEEL and REL_HWHEEL totals), the pointer and the seat's
//       modifiers ("seat: mods 0x<UI_MOD_* bits>", io/ui.mlir).  `watch`
//       takes the input focus (io/ui.mlir: a UI target with text input on)
//       and prints up to count (default 16) UI events (key, text, motion,
//       button, wheel), stopping when none arrives for `seconds` (default
//       10), then gives the focus back; a button event shows its click
//       count (2: double click), and a release is followed by the
//       gesture since the press ("input D: gesture DX DY in T ms,
//       velocity VX VY px/s, path P px", io/ui.mlir's gesture history:
//       P sums every step the queue coalesced away); `keys` does
//       the same with text input off.  `led` sends an EV_LED report on the device's status
//       queue.  `pointer` prints every pointer's snapshot (input_pointer:
//       ABS_X / ABS_Y, REL_X / REL_Y and wheel totals, buttons, frames).
//   gpu
//       negotiated features, scanouts with their modes, display changes
//       processed, and the EDID base block (VESA E-EDID 1.4 §3: vendor id,
//       product code, year of manufacture, monitor name descriptor 0xFC,
//       preferred mode = the first detailed timing descriptor).
//   vcrypto [bench [KiB] | sha256 <text> | hmac <key> <text> | ecdsa <text>]
//       services and algorithm masks (virtio 1.2 §5.9.5).  `bench`
//       encrypts KiB (default 64, a multiple of 4 up to 1024) of random
//       data with AES-128-CBC and AES-128-GCM in 4 KiB requests, decrypts
//       it again, checks the round trip and prints the encryption
//       throughput.  `sha256` hashes the text (words joined by single
//       spaces, at most 1 KiB) with the device's HASH service and `hmac`
//       computes HMAC-SHA-256 with its MAC service; both print the digest
//       and compare it with the guest's crypto/sha256.mlir / hmac.mlir
//       (status 1 on a mismatch).  `ecdsa` makes a P-256 key pair
//       (crypto/ecdsa.mlir), has the device's AKCIPHER service sign
//       SHA-256(text) with the private key (ECPrivateKey session) and
//       verifies that with the guest, has the device verify the guest's
//       signature (public key session) and refuse it for an altered
//       digest.  Sessions are destroyed afterwards; O(text) besides the
//       device requests and the curve arithmetic (O(1) scalar
//       multiplications).
//   scsi [<target>:<lun>] [read <lba> [blocks] | write <lba> <text> | sync
//        | tmf <function> [arg]]
//       READ CAPACITY (16) and TEST UNIT READY of the logical unit (default
//       0:0) with the sense of a failed TEST UNIT READY (key/ASC/ASCQ,
//       SPC-5 §4.4), the events received and the command timeouts with
//       their recovery (scsi_eh_stat).  `read` hex-dumps up to 8 blocks,
//       `write` stores the text in one zero-padded block, `sync` is
//       SYNCHRONIZE CACHE (10).  `tmf` sends a task management function
//       (virtio 1.2 §5.6.6.2) and prints its response: abort, abort-set,
//       clear-aca, clear-set, nexus (I_T NEXUS RESET), reset (LOGICAL UNIT
//       RESET), query, query-set with the task tag arg (default 0);
//       an-query / an-subscribe with the event mask arg (default 0x7e,
//       every event) print the response and event_actual; eh runs the
//       timeout handler's ladder for tag arg and prints the level reached.
//
// Every command costs O(output) besides its device requests; `vcrypto
// bench` and `scsi read` allocate their buffers (O(KiB), O(blocks)).
module {
  llvm.mlir.global external constant @sh_usage_mem() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_rtc() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_snd() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_input() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_gpu() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_vcrypto() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_scsi() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_civil_fmt("%F %T\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @s_0x("0x\00")
  llvm.mlir.global internal constant @s_error("error \00")
  llvm.mlir.global internal constant @e_mem("mem\00")
  llvm.mlir.global internal constant @s_balloon_target("balloon: target \00")
  llvm.mlir.global internal constant @s_pages_actual(" pages, actual \00")
  llvm.mlir.global internal constant @s_held(", held \00")
  llvm.mlir.global internal constant @s_features(", features \00")
  llvm.mlir.global internal constant @s_balloon_stats_requests("balloon: stats requests \00")
  llvm.mlir.global internal constant @s_reported(", reported \00")
  llvm.mlir.global internal constant @s_pages_hinted(" pages, hinted \00")
  llvm.mlir.global internal constant @s_pages_in(" pages in \00")
  llvm.mlir.global internal constant @s_rounds(" rounds\0A\00")
  llvm.mlir.global internal constant @s_balloon_off("balloon: routine activity off (balloon=off)\0A\00")
  llvm.mlir.global internal constant @s_vmem_region("vmem: region \00")
  llvm.mlir.global internal constant @s_usable(", usable \00")
  llvm.mlir.global internal constant @s_mib_block(" MiB, block \00")
  llvm.mlir.global internal constant @s_kib_node(" KiB, node \00")
  llvm.mlir.global internal constant @s_vmem_plugged("vmem: plugged \00")
  llvm.mlir.global internal constant @s_mib_requested(" MiB, requested \00")
  llvm.mlir.global internal constant @s_mib(" MiB\0A\00")
  llvm.mlir.global internal constant @e_mem_plug("mem plug\00")
  llvm.mlir.global internal constant @s_plugged("plugged \00")
  llvm.mlir.global internal constant @e_mem_unplug("mem unplug\00")
  llvm.mlir.global internal constant @s_unplugged("unplugged \00")
  llvm.mlir.global internal constant @e_mem_state("mem state\00")
  llvm.mlir.global internal constant @s_plugged2("plugged\0A\00")
  llvm.mlir.global internal constant @s_unplugged2("unplugged\0A\00")
  llvm.mlir.global internal constant @s_mixed("mixed\0A\00")
  llvm.mlir.global internal constant @s_blocks_at(" blocks at \00")
  llvm.mlir.global internal constant @w_plug("plug\00")
  llvm.mlir.global internal constant @w_unplug("unplug\00")
  llvm.mlir.global internal constant @w_state("state\00")
  llvm.mlir.global internal constant @w_unplug_all("unplug-all\00")
  llvm.mlir.global internal constant @w_resize("resize\00")
  llvm.mlir.global internal constant @w_pools("pools\00")
  llvm.mlir.global internal constant @w_check("check\00")
  llvm.mlir.global internal constant @s_check_ok("phys: check ok, free blocks \00")
  llvm.mlir.global internal constant @s_check_bad("phys: check found \00")
  llvm.mlir.global internal constant @s_check_incons(" inconsistencies in free blocks \00")
  llvm.mlir.global internal constant @s_check_pages(" pages \00")
  llvm.mlir.global internal constant @s_pool_phys("phys: managed \00")
  llvm.mlir.global internal constant @s_pool_free(" free \00")
  llvm.mlir.global internal constant @s_pool_movpb(" pages, pageblocks movable \00")
  llvm.mlir.global internal constant @s_pool_unmovpb(" unmovable \00")
  llvm.mlir.global internal constant @s_pool_hot(", hot blocks online \00")
  llvm.mlir.global internal constant @s_pool_slab("slab \00")
  llvm.mlir.global internal constant @s_pool_stride(": stride \00")
  llvm.mlir.global internal constant @s_pool_inuse(" in use \00")
  llvm.mlir.global internal constant @s_pool_cached(" cached \00")
  llvm.mlir.global internal constant @s_pool_slabs(" free slots, slabs \00")
  llvm.mlir.global internal constant @s_pool_bytes(" bytes \00")
  llvm.mlir.global internal constant @s_pool_meta(" meta \00")
  llvm.mlir.global internal constant @s_pool_tlsf("tlsf: areas \00")
  llvm.mlir.global internal constant @s_pool_tused(" in use \00")
  llvm.mlir.global internal constant @s_pool_blocks(" bytes in \00")
  llvm.mlir.global internal constant @s_pool_tfree(" blocks, free \00")
  llvm.mlir.global internal constant @s_pool_arena("arena: arenas \00")
  llvm.mlir.global internal constant @s_pool_held(" held \00")
  llvm.mlir.global internal constant @s_pool_trimmed(" bytes, trimmed \00")
  llvm.mlir.global internal constant @s_pool_codec("codec: cached \00")
  llvm.mlir.global internal constant @s_pool_creuse(" bytes, reuses \00")
  llvm.mlir.global internal constant @s_pool_calloc(" allocations \00")
  llvm.mlir.global internal constant @s_pool_crel(" released \00")
  llvm.mlir.global internal constant @s_pool_mesh("mesh: frames \00")
  llvm.mlir.global internal constant @s_pool_spans(" spans \00")
  llvm.mlir.global internal constant @s_pool_live(" live \00")
  llvm.mlir.global internal constant @s_pool_meshes(" meshes \00")
  llvm.mlir.global internal constant @s_pool_reloc(" relocated \00")
  llvm.mlir.global internal constant @s_pool_saved(" saved \00")
  llvm.mlir.global internal constant @s_pool_bycls(" by class \00")
  llvm.mlir.global internal constant @s_pool_g0("group asset: areas \00")
  llvm.mlir.global internal constant @s_pool_g1("group chunk: areas \00")
  llvm.mlir.global internal constant @s_pool_g2("group pinned: areas \00")
  llvm.mlir.global internal constant @s_pool_imgc("imgcache: entries \00")
  llvm.mlir.global internal constant @s_pool_ibytes(" bytes \00")
  llvm.mlir.global internal constant @s_pool_hits(" hits \00")
  llvm.mlir.global internal constant @s_pool_misses(" misses \00")
  llvm.mlir.global internal constant @s_pool_evicted(" evicted \00")
  llvm.mlir.global internal constant @s_pool_retired(", retired \00")
  llvm.mlir.global internal constant @s_pool_freed(" freed \00")
  llvm.mlir.global internal constant @s_pool_era(" era \00")
  llvm.mlir.global internal constant @e_mem_unplug_all("mem unplug-all\00")
  llvm.mlir.global internal constant @s_unplugged_every_block("unplugged every block\0A\00")
  llvm.mlir.global internal constant @e_mem_resize("mem resize\00")
  llvm.mlir.global internal constant @e_rtc("rtc\00")
  llvm.mlir.global internal constant @ty_utc("utc\00")
  llvm.mlir.global internal constant @ty_tai("tai\00")
  llvm.mlir.global internal constant @ty_monotonic("monotonic\00")
  llvm.mlir.global internal constant @ty_utc_smeared("utc-smeared\00")
  llvm.mlir.global internal constant @ty_utc_maybe_smeared("utc-maybe-smeared\00")
  llvm.mlir.global internal constant @s_clock("clock \00")
  llvm.mlir.global internal constant @s_colon(": \00")
  llvm.mlir.global internal constant @s_type("type \00")
  llvm.mlir.global internal constant @s_s(" s\00")
  llvm.mlir.global internal constant @s_wall_clock(" (wall clock)\00")
  llvm.mlir.global internal constant @s_alarm("alarm: \00")
  llvm.mlir.global internal constant @s_not_supported("not supported\00")
  llvm.mlir.global internal constant @s_enabled(", enabled\00")
  llvm.mlir.global internal constant @s_disabled("disabled\00")
  llvm.mlir.global internal constant @e_rtc_alarm("rtc alarm\00")
  llvm.mlir.global internal constant @s_alarm_fired("alarm fired \00")
  llvm.mlir.global internal constant @s_us_after_its_time(" us after its time\0A\00")
  llvm.mlir.global internal constant @w_alarm("alarm\00")
  llvm.mlir.global internal constant @w_off("off\00")
  llvm.mlir.global internal constant @s_alarm_disabled("alarm disabled\0A\00")
  llvm.mlir.global internal constant @e_snd("snd\00")
  llvm.mlir.global internal constant @s_snd_streams("snd: streams \00")
  llvm.mlir.global internal constant @s_jacks(", jacks \00")
  llvm.mlir.global internal constant @s_chmaps(", chmaps \00")
  llvm.mlir.global internal constant @d_output("output\00")
  llvm.mlir.global internal constant @d_input("input\00")
  llvm.mlir.global internal constant @s_stream("stream \00")
  llvm.mlir.global internal constant @s_channels(", channels \00")
  llvm.mlir.global internal constant @s_dash("-\00")
  llvm.mlir.global internal constant @s_formats(", formats \00")
  llvm.mlir.global internal constant @s_rates(", rates \00")
  llvm.mlir.global internal constant @s_jack("jack \00")
  llvm.mlir.global internal constant @j_connected("connected\00")
  llvm.mlir.global internal constant @j_disconnected("disconnected\00")
  llvm.mlir.global internal constant @s_defconf(", defconf \00")
  llvm.mlir.global internal constant @s_chmap("chmap \00")
  llvm.mlir.global internal constant @s_positions(", positions\00")
  llvm.mlir.global internal constant @s_events_jack_connected("events: jack connected \00")
  llvm.mlir.global internal constant @s_disconnected(", disconnected \00")
  llvm.mlir.global internal constant @s_period_elapsed(", period elapsed \00")
  llvm.mlir.global internal constant @s_xrun(", xrun \00")
  llvm.mlir.global internal constant @e_snd_rec("snd rec\00")
  llvm.mlir.global internal constant @s_recorded("recorded \00")
  llvm.mlir.global internal constant @s_rec_format(" frames (48000 Hz, 2 channels) as object \00")
  llvm.mlir.global internal constant @s_comma(", \00")
  llvm.mlir.global internal constant @s_bytes(" bytes\0A\00")
  llvm.mlir.global internal constant @w_rec("rec\00")
  llvm.mlir.global internal constant @w_ctl("ctl\00")
  llvm.mlir.global internal constant @w_tlv("tlv\00")
  llvm.mlir.global internal constant @e_snd_ctl("snd ctl\00")
  llvm.mlir.global internal constant @s_ctl("ctl \00")
  llvm.mlir.global internal constant @s_ctl_tlv(" tlv:\00")
  llvm.mlir.global internal constant @s_access(", access\00")
  llvm.mlir.global internal constant @s_range(", range \00")
  llvm.mlir.global internal constant @s_items(", items \00")
  llvm.mlir.global internal constant @s_value(", value\00")
  llvm.mlir.global internal constant @s_control(", control \00")
  llvm.mlir.global internal constant @s_bar("|\00")
  llvm.mlir.global internal constant @s_slash("/\00")
  llvm.mlir.global internal constant @s_lparen(" (\00")
  llvm.mlir.global internal constant @s_rparen(")\00")
  // Control element types, roles and access rights (virtio 1.3
  // §5.14.6.10), each NUL-terminated in a 16-byte slot.
  llvm.mlir.global internal constant @ctl_types(", boolean\00\00\00\00\00\00\00, integer\00\00\00\00\00\00\00, integer64\00\00\00\00\00, enumerated\00\00\00\00, bytes\00\00\00\00\00\00\00\00\00, iec958\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @ctl_roles(", undefined\00\00\00\00\00, volume\00\00\00\00\00\00\00\00, mute\00\00\00\00\00\00\00\00\00\00, gain\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @ctl_access(" r\00\00\00\00\00\00\00\00\00\00\00\00\00\00 w\00\00\00\00\00\00\00\00\00\00\00\00\00\00 volatile\00\00\00\00\00\00\00 inactive\00\00\00\00\00\00\00 tlv-r\00\00\00\00\00\00\00\00\00\00 tlv-w\00\00\00\00\00\00\00\00\00\00 tlv-c\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @e_input("input\00")
  llvm.mlir.global internal constant @ax_x(" x \00")
  llvm.mlir.global internal constant @ax_y(" y \00")
  llvm.mlir.global internal constant @s_input("input \00")
  llvm.mlir.global internal constant @s_serial(", serial \00")
  llvm.mlir.global internal constant @s_comma1(",\00")
  llvm.mlir.global internal constant @s_keyboard(" keyboard\00")
  llvm.mlir.global internal constant @s_leds(" leds\00")
  llvm.mlir.global internal constant @s_pointer(" pointer\00")
  llvm.mlir.global internal constant @s_ids(", ids \00")
  llvm.mlir.global internal constant @s_props(", props \00")
  llvm.mlir.global internal constant @s_px(": x \00")
  llvm.mlir.global internal constant @s_py(" y \00")
  llvm.mlir.global internal constant @s_prel(" rel \00")
  llvm.mlir.global internal constant @s_pwheel(" wheel \00")
  llvm.mlir.global internal constant @s_phwheel(" hwheel \00")
  llvm.mlir.global internal constant @s_pbuttons(" buttons \00")
  llvm.mlir.global internal constant @s_ppackets(" packets \00")
  llvm.mlir.global internal constant @w_pointer("pointer\00")
  llvm.mlir.global internal constant @s_dotdot("..\00")
  llvm.mlir.global internal constant @s_mouse(" mouse\00")
  llvm.mlir.global internal constant @ue_key("key \00")
  llvm.mlir.global internal constant @ue_text("text \00")
  llvm.mlir.global internal constant @ue_motion("motion \00")
  llvm.mlir.global internal constant @ue_button("button \00")
  llvm.mlir.global internal constant @ue_wheel("wheel \00")
  llvm.mlir.global internal constant @ue_down(" down\00")
  llvm.mlir.global internal constant @ue_up(" up\00")
  llvm.mlir.global internal constant @ue_repeat(" repeat\00")
  llvm.mlir.global internal constant @ue_mods(" mods \00")
  llvm.mlir.global internal constant @ue_at(" at \00")
  llvm.mlir.global internal constant @ue_by(" by \00")
  llvm.mlir.global internal constant @ue_clicks(" clicks \00")
  llvm.mlir.global internal constant @ue_gesture("gesture \00")
  llvm.mlir.global internal constant @ue_in(" in \00")
  llvm.mlir.global internal constant @ue_ms(" ms, velocity \00")
  llvm.mlir.global internal constant @ue_pxs(" px/s, path \00")
  llvm.mlir.global internal constant @ue_px(" px\00")
  llvm.mlir.global internal constant @st_frames("frames \00")
  llvm.mlir.global internal constant @st_lost(", lost \00")
  llvm.mlir.global internal constant @st_mods("seat: mods \00")
  llvm.mlir.global internal constant @st_keys(", keys\00")
  llvm.mlir.global internal constant @st_abs(", abs x \00")
  llvm.mlir.global internal constant @st_rel(", rel x \00")
  llvm.mlir.global internal constant @st_wheel(" wheel \00")
  llvm.mlir.global internal constant @st_hwheel(" hwheel \00")
  llvm.mlir.global internal constant @st_err(", repost error \00")
  llvm.mlir.global internal constant @st_pointer("pointer \00")
  llvm.mlir.global internal constant @st_buttons(", buttons \00")
  llvm.mlir.global internal constant @s_events("events: \00")
  llvm.mlir.global internal constant @e_input_watch("input watch\00")
  llvm.mlir.global internal constant @w_on("on\00")
  llvm.mlir.global internal constant @e_input_led("input led\00")
  llvm.mlir.global internal constant @s_led(": led \00")
  llvm.mlir.global internal constant @s_space(" \00")
  llvm.mlir.global internal constant @w_watch("watch\00")
  llvm.mlir.global internal constant @w_led("led\00")
  llvm.mlir.global internal constant @w_keys("keys\00")
  llvm.mlir.global internal constant @s_edid("edid: \00")
  llvm.mlir.global internal constant @s_product(" product \00")
  llvm.mlir.global internal constant @s_year(", year \00")
  llvm.mlir.global internal constant @s_preferred(", preferred \00")
  llvm.mlir.global internal constant @s_x("x\00")
  llvm.mlir.global internal constant @s_name(", name \00")
  llvm.mlir.global internal constant @e_gpu("gpu\00")
  llvm.mlir.global internal constant @s_gpu_features("gpu: features \00")
  llvm.mlir.global internal constant @s_gpu_reset("reset\00")
  llvm.mlir.global internal constant @m_gpu_reset("gpu: reset, generation \00")
  llvm.mlir.global internal constant @s_gpu_fill("fill\00")
  llvm.mlir.global internal constant @m_gpu_fill("gpu: frame fill ranges \00")
  llvm.mlir.global internal constant @m_gpu_was(", was \00")
  llvm.mlir.global internal constant @e_gpu_reset("gpu reset\00")
  llvm.mlir.global internal constant @s_scanouts(", scanouts \00")
  llvm.mlir.global internal constant @s_capsets(", capsets \00")
  llvm.mlir.global internal constant @s_display_changes(", display changes \00")
  llvm.mlir.global internal constant @s_display("display \00")
  llvm.mlir.global internal constant @s_at(" at \00")
  llvm.mlir.global internal constant @s_edid_none("edid: none\0A\00")
  llvm.mlir.global internal constant @e_vcrypto_bench("vcrypto bench\00")
  llvm.mlir.global internal constant @n_aes_128_cbc("aes-128-cbc: \00")
  llvm.mlir.global internal constant @n_aes_128_gcm("aes-128-gcm: \00")
  llvm.mlir.global internal constant @s_kib_in(" KiB in \00")
  llvm.mlir.global internal constant @s_us(" us, \00")
  llvm.mlir.global internal constant @s_mib_s_round_trip_ok(" MiB/s, round trip ok\00")
  llvm.mlir.global internal constant @s_unsupported("unsupported\00")
  llvm.mlir.global internal constant @w_bench("bench\00")
  llvm.mlir.global internal constant @w_sha256("sha256\00")
  llvm.mlir.global internal constant @w_hmac("hmac\00")
  llvm.mlir.global internal constant @w_ecdsa("ecdsa\00")
  llvm.mlir.global internal constant @e_vcrypto_sha256("vcrypto sha256\00")
  llvm.mlir.global internal constant @e_vcrypto_hmac("vcrypto hmac\00")
  llvm.mlir.global internal constant @e_vcrypto_ecdsa("vcrypto ecdsa\00")
  llvm.mlir.global internal constant @s_sha256("sha-256: \00")
  llvm.mlir.global internal constant @s_hmac256("hmac-sha-256: \00")
  llvm.mlir.global internal constant @s_matches(", matches software\0A\00")
  llvm.mlir.global internal constant @s_mismatch(", MISMATCH with software\0A\00")
  llvm.mlir.global internal constant @s_ecdsa_ok("ecdsa p-256: device signature verified by software, software signature verified by device, altered digest rejected\0A\00")
  llvm.mlir.global internal constant @s_ecdsa_bad("ecdsa p-256: FAILED\0A\00")
  // ECPrivateKey (RFC 5915) of a P-256 scalar: SEQUENCE { version 1,
  // privateKey OCTET STRING (32) .. , [0] namedCurve prime256v1 }.
  llvm.mlir.global internal constant @ec_der_head("\30\31\02\01\01\04\20")
  llvm.mlir.global internal constant @ec_der_tail("\A0\0A\06\08\2A\86\48\CE\3D\03\01\07")
  llvm.mlir.global internal constant @sv_akcipher("akcipher\00")
  llvm.mlir.global internal constant @s_hash_algos(", hash algos \00")
  llvm.mlir.global internal constant @s_mac_algos(", mac algos \00")
  llvm.mlir.global internal constant @s_akcipher_algos(", akcipher algos \00")
  llvm.mlir.global internal constant @e_vcrypto("vcrypto\00")
  llvm.mlir.global internal constant @s_vcrypto_services("vcrypto: services \00")
  llvm.mlir.global internal constant @s_open(" (\00")
  llvm.mlir.global internal constant @sv_cipher("cipher\00")
  llvm.mlir.global internal constant @sv_hash("hash\00")
  llvm.mlir.global internal constant @sv_mac("mac\00")
  llvm.mlir.global internal constant @sv_aead("aead\00")
  llvm.mlir.global internal constant @s_cipher_algos("), cipher algos \00")
  llvm.mlir.global internal constant @s_aead_algos(", aead algos \00")
  llvm.mlir.global internal constant @s_scsi("scsi \00")
  llvm.mlir.global internal constant @s_blocks_of(" blocks of \00")
  llvm.mlir.global internal constant @s_bytes2(" bytes\00")
  llvm.mlir.global internal constant @s_ready(", ready\00")
  llvm.mlir.global internal constant @s_not_ready(", not ready (\00")
  llvm.mlir.global internal constant @s_sp8(")\00")
  llvm.mlir.global internal constant @s_scsi_events("scsi: events \00")
  llvm.mlir.global internal constant @e_scsi_read("scsi read\00")
  llvm.mlir.global internal constant @e_scsi_write("scsi write\00")
  llvm.mlir.global internal constant @s_wrote("wrote \00")
  llvm.mlir.global internal constant @s_bytes_to_lba(" bytes to lba \00")
  llvm.mlir.global internal constant @w_read("read\00")
  llvm.mlir.global internal constant @w_write("write\00")
  llvm.mlir.global internal constant @w_sync("sync\00")
  llvm.mlir.global internal constant @w_tmf("tmf\00")
  llvm.mlir.global internal constant @tw0("abort\00")
  llvm.mlir.global internal constant @tw1("abort-set\00")
  llvm.mlir.global internal constant @tw2("clear-aca\00")
  llvm.mlir.global internal constant @tw3("clear-set\00")
  llvm.mlir.global internal constant @tw4("nexus\00")
  llvm.mlir.global internal constant @tw5("reset\00")
  llvm.mlir.global internal constant @tw6("query\00")
  llvm.mlir.global internal constant @tw7("query-set\00")
  llvm.mlir.global internal constant @tw8("an-query\00")
  llvm.mlir.global internal constant @tw9("an-subscribe\00")
  llvm.mlir.global internal constant @tw10("eh\00")
  llvm.mlir.global internal constant @r_bad_target("bad target\00")
  llvm.mlir.global internal constant @r_incorrect_lun("incorrect lun\00")
  llvm.mlir.global internal constant @s_tmf("tmf \00")
  llvm.mlir.global internal constant @s_events_actual(", events \00")
  llvm.mlir.global internal constant @s_eh_level("eh: level \00")
  llvm.mlir.global internal constant @s_sense(", sense \00")
  llvm.mlir.global internal constant @s_scsi_timeouts(", timeouts \00")
  llvm.mlir.global internal constant @s_eh_counts(" (query found \00")
  llvm.mlir.global internal constant @s_eh_abort(", abort \00")
  llvm.mlir.global internal constant @s_eh_lur(", lu reset \00")
  llvm.mlir.global internal constant @s_eh_nexus(", nexus reset \00")
  llvm.mlir.global internal constant @s_eh_dev(", device reset \00")
  llvm.mlir.global internal constant @e_scsi("scsi\00")
  llvm.mlir.global internal constant @e_scsi_sync("scsi sync\00")
  llvm.mlir.global internal constant @s_synchronized("synchronized\0A\00")
  llvm.mlir.global internal constant @e_scsi_tmf("scsi tmf\00")
  llvm.mlir.global internal constant @r_function_complete("function complete\00")
  llvm.mlir.global internal constant @r_function_succeeded("function succeeded\00")
  llvm.mlir.global internal constant @r_function_rejected("function rejected\00")
  llvm.mlir.global internal constant @s_response("response \00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @balloon_actual() -> i64
  llvm.func @balloon_features() -> i64
  llvm.func @balloon_hint_rounds() -> i64
  llvm.func @balloon_hinted_pages() -> i64
  llvm.func @balloon_pages() -> i64
  llvm.func @balloon_reported_pages() -> i64
  llvm.func @balloon_stats_requests() -> i64
  llvm.func @balloon_target() -> i64
  llvm.func @balloon_routine() -> i1
  llvm.func @free(!llvm.ptr)
  llvm.func @gpu_available() -> i1
  llvm.func @gpu_display(i64, !llvm.ptr) -> i64
  llvm.func @gpu_display_gen() -> i64
  llvm.func @gpu_edid() -> !llvm.ptr
  llvm.func @gpu_edid_size() -> i64
  llvm.func @gpu_features() -> i64
  llvm.func @gpu_reset() -> i64
  llvm.func @gpur_fill_ranges(i64) -> i64
  llvm.func @gpu_generation() -> i64
  llvm.func @gpu_num_capsets() -> i64
  llvm.func @gpu_num_scanouts() -> i64
  llvm.func @input_abs_range(i64, i64, !llvm.ptr) -> i64
  llvm.func @input_dev_kind(i64) -> i64
  llvm.func @input_dev_ids(i64, !llvm.ptr) -> i64
  llvm.func @input_dev_props(i64) -> i64
  llvm.func @input_pointer(i64, !llvm.ptr) -> i64
  llvm.func @input_dev_name(i64, !llvm.ptr, i64) -> i64
  llvm.func @input_dev_serial(i64, !llvm.ptr, i64) -> i64
  llvm.func @input_devices() -> i64
  llvm.func @input_key_down(i64, i64) -> i64
  llvm.func @input_axis(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @input_dev_stats(i64, !llvm.ptr) -> i64
  llvm.func @ui_target_open() -> i64
  llvm.func @ui_target_close(i64) -> i64
  llvm.func @ui_focus(i64) -> i64
  llvm.func @ui_text_input(i64, i64) -> i64
  llvm.func @ui_event_next(i64, !llvm.ptr, i64) -> i64
  llvm.func @ui_pointer(!llvm.ptr) -> i64
  llvm.func @ui_mods() -> i64
  llvm.func @ui_gesture(!llvm.ptr) -> i64
  llvm.func @ui_gesture_history(!llvm.ptr, i64) -> i64
  llvm.func @input_set_led(i64, i64, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @rtc_alarm_disable() -> i64
  llvm.func @rtc_alarm_read(!llvm.ptr) -> i64
  llvm.func @tz_utc(!llvm.ptr)
  llvm.func @tz_local(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @time_fmt(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @rtc_clock_type(i64) -> i64
  llvm.func @rtc_clocks() -> i64
  llvm.func @rtc_read(i64) -> i64
  llvm.func @rtc_set_alarm(i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @rtc_wall_clock() -> i64
  llvm.func @rtc_wall_ns() -> i64
  llvm.func @scsi_capacity(i64, !llvm.ptr) -> i64
  llvm.func @scsi_cdb_tur(!llvm.ptr)
  llvm.func @scsi_events() -> i64
  llvm.func @scsi_exec_sense(i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @scsi_an(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @scsi_eh(i64, i64) -> i64
  llvm.func @scsi_eh_stat(i64) -> i64
  llvm.func @scsi_present() -> i1
  llvm.func @scsi_read(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @scsi_sync(i64) -> i64
  llvm.func @scsi_tmf(i64, i64, i64) -> i64
  llvm.func @scsi_write(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_errname(i64) -> !llvm.ptr
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_putfrac(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_puti(!llvm.ptr, i64) -> i64
  llvm.func @sh_putpad(!llvm.ptr, i64, i64, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @snd_available() -> i1
  llvm.func @snd_capture_close() -> i64
  llvm.func @snd_capture_open(i64, i64, i64) -> i64
  llvm.func @snd_capture_read(!llvm.ptr, i64, i64) -> i64
  llvm.func @snd_chmap_info(i64, !llvm.ptr) -> i64
  llvm.func @snd_config(i64) -> i64
  llvm.func @snd_ctl_info(i64, !llvm.ptr) -> i64
  llvm.func @snd_ctl_enum_items(i64, !llvm.ptr, i64) -> i64
  llvm.func @snd_ctl_read(i64, !llvm.ptr) -> i64
  llvm.func @snd_ctl_write(i64, !llvm.ptr) -> i64
  llvm.func @snd_ctl_tlv(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @snd_event_count(i64) -> i64
  llvm.func @snd_jack_connected(i64) -> i1
  llvm.func @snd_jack_info(i64, !llvm.ptr) -> i64
  llvm.func @snd_pcm_info(i64, !llvm.ptr) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @vcrypto_aead(i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @vcrypto_aead_algos() -> i64
  llvm.func @vcrypto_aead_session(i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @vcrypto_cipher(i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @vcrypto_cipher_algos() -> i64
  llvm.func @vcrypto_cipher_session(i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vcrypto_services() -> i64
  llvm.func @vcrypto_hash_algos() -> i64
  llvm.func @vcrypto_mac_algos() -> i64
  llvm.func @vcrypto_akcipher_algos() -> i64
  llvm.func @vcrypto_hash_session(i64, i64, !llvm.ptr) -> i64
  llvm.func @vcrypto_mac_session(i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vcrypto_akcipher_session(i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @vcrypto_hash(i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @vcrypto_mac(i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @vcrypto_akcipher(i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @sh_puthexpad(!llvm.ptr, i64, i64) -> i64
  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @sh_arg_i64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @sh_arg_join_into(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @hmac_sha256(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @ecdsa_p256_keygen(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @ecdsa_p256_sign(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @ecdsa_sig_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @ecdsa_verify_der(i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @vcrypto_session_destroy(i64, i64) -> i64
  llvm.func @vmem_config(i64) -> i64
  llvm.func @vmem_plug(i64, i64) -> i64
  llvm.func @vmem_present() -> i1
  llvm.func @vmem_resize() -> i64
  llvm.func @phys_stat(i64) -> i64
  llvm.func @phys_check(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @slab_cache_stat(i64, i64) -> i64
  llvm.func @slab_cache_name(i64) -> !llvm.ptr
  llvm.func @var_stat(i64) -> i64
  llvm.func @tlsf_stat(!llvm.ptr, i64) -> i64
  llvm.func @grp_pool(i64) -> !llvm.ptr
  llvm.func @imgc_stat(i64) -> i64
  llvm.func @arena_stat(i64) -> i64
  llvm.func @mesh_stat(i64) -> i64
  llvm.func @codec_ws_stat(i64) -> i64
  llvm.func @vmem_state(i64, i64) -> i64
  llvm.func @vmem_unplug(i64, i64) -> i64
  llvm.func @vmem_unplug_all() -> i64
  llvm.func @wav_encode_s16(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64

  func.func private @str(%ctx: !llvm.ptr, %s: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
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
  func.func private @chr(%ctx: !llvm.ptr, %c: i8) {
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }
  func.func private @nl(%ctx: !llvm.ptr) {
    %c = arith.constant 10 : i8
    func.call @chr(%ctx, %c) : (!llvm.ptr, i8) -> ()
    return
  }
  // "0x" and v in hex.
  func.func private @hex(%ctx: !llvm.ptr, %v: i64) {
    %p = llvm.mlir.addressof @s_0x : !llvm.ptr
    func.call @str(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
    %r = llvm.call @sh_puthex(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }
  // A negative errno as its name, or "error -N".
  func.func private @err(%ctx: !llvm.ptr, %e: i64) {
    %name = llvm.call @sh_errname(%e) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %known = llvm.icmp "ne" %name, %null : !llvm.ptr
    scf.if %known {
      func.call @str(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %p = llvm.mlir.addressof @s_error : !llvm.ptr
      func.call @str(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @inum(%ctx, %e) : (!llvm.ptr, i64) -> ()
    }
    return
  }
  // Word i as a number in [lo, hi], or `dflt` when argc <= i; second
  // result: false when the word is malformed or out of range.
  func.func private @arg_opt(%ctx: !llvm.ptr, %i: i64, %dflt: i64, %lo: i64, %hi: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %has = arith.cmpi ult, %i, %argc : i64
    %r:2 = scf.if %has -> (i64, i1) {
      %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %e_v, %e = func.call @sh_arg_u64(%ctx, %i) : (!llvm.ptr, i64) -> (i64, i64)
      %e_z = arith.constant 0 : i64
      %e_ok = arith.cmpi eq, %e, %e_z : i64
      %e_old = llvm.load %out : !llvm.ptr -> i64
      %e_s = arith.select %e_ok, %e_v, %e_old : i64
      llvm.store %e_s, %out : i64, !llvm.ptr
      %v = llvm.load %out : !llvm.ptr -> i64
      %parsed = arith.cmpi eq, %e, %c0 : i64
      %ge = arith.cmpi uge, %v, %lo : i64
      %le = arith.cmpi ule, %v, %hi : i64
      %inr = arith.andi %ge, %le : i1
      %ok = arith.andi %parsed, %inr : i1
      scf.yield %v, %ok : i64, i1
    } else {
      scf.yield %dflt, %true : i64, i1
    }
    return %r#0, %r#1 : i64, i1
  }
  // Prints `len` bytes of p, at most max, stopping at a NUL.
  func.func private @bytes(%ctx: !llvm.ptr, %p: !llvm.ptr, %len: i64, %max: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i8
    %n = arith.minsi %len, %max : i64
    %end = scf.while (%i = %c0) : (i64) -> i64 {
      %in = arith.cmpi slt, %i, %n : i64
      %go = scf.if %in -> (i1) {
        %bp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %nz = arith.cmpi ne, %b, %z : i8
        scf.yield %nz : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%j: i64):
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1 : i64
    }
    %r = llvm.call @sh_write(%ctx, %p, %end) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }
  // Civil UTC "YYYY-MM-DD HH:MM:SS.mmm" of ns since 1970-01-01
  // (lib/time: tz_utc, tz_local, time_fmt "%F %T"; ns < 2^63 is far inside
  // tz_local's range and the text fits the buffer, so neither fails).
  func.func private @civil(%ctx: !llvm.ptr, %ns: i64) {
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c1e6 = arith.constant 1000000 : i64
    %c1e9 = arith.constant 1000000000 : i64
    %zero = arith.constant 48 : i8
    %dot = arith.constant 46 : i8
    %secs = arith.divui %ns, %c1e9 : i64
    %nsr = arith.remui %ns, %c1e9 : i64
    %ms = arith.divui %nsr, %c1e6 : i64
    %tzsz = layout.size @tz
    %tmsz = layout.size @tm_local
    %tz = llvm.alloca %tzsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tm = llvm.alloca %tmsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    llvm.call @tz_utc(%tz) : (!llvm.ptr) -> ()
    %e = llvm.call @tz_local(%tz, %secs, %tm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %f = llvm.mlir.addressof @s_civil_fmt : !llvm.ptr
    %n = llvm.call @time_fmt(%buf, %c32, %f, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %w = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @chr(%ctx, %dot) : (!llvm.ptr, i8) -> ()
    %a = llvm.call @sh_putpad(%ctx, %ms, %c3, %zero) : (!llvm.ptr, i64, i64, i8) -> i64
    return
  }

  //===-- mem ---------------------------------------------------------------===//

  func.func private @mem_show(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %enodev = arith.constant -19 : i64
    %held = llvm.call @balloon_pages() : () -> i64
    %hasb = arith.cmpi sge, %held, %c0 : i64
    %hasv = llvm.call @vmem_present() : () -> i1
    %any = arith.ori %hasb, %hasv : i1
    cf.cond_br %any, ^balloon, ^none
  ^none:
    %f1 = llvm.mlir.addressof @e_mem : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %f1, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^balloon:
    scf.if %hasb {
      %target = llvm.call @balloon_target() : () -> i64
      %actual = llvm.call @balloon_actual() : () -> i64
      %feat = llvm.call @balloon_features() : () -> i64
      %stats = llvm.call @balloon_stats_requests() : () -> i64
      %rep = llvm.call @balloon_reported_pages() : () -> i64
      %hint = llvm.call @balloon_hinted_pages() : () -> i64
      %rounds = llvm.call @balloon_hint_rounds() : () -> i64
      %p2 = llvm.mlir.addressof @s_balloon_target : !llvm.ptr
      func.call @str(%ctx, %p2) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %target) : (!llvm.ptr, i64) -> ()
      %p3 = llvm.mlir.addressof @s_pages_actual : !llvm.ptr
      func.call @str(%ctx, %p3) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %actual) : (!llvm.ptr, i64) -> ()
      %p4 = llvm.mlir.addressof @s_held : !llvm.ptr
      func.call @str(%ctx, %p4) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %held) : (!llvm.ptr, i64) -> ()
      %p5 = llvm.mlir.addressof @s_features : !llvm.ptr
      func.call @str(%ctx, %p5) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @hex(%ctx, %feat) : (!llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      %p6 = llvm.mlir.addressof @s_balloon_stats_requests : !llvm.ptr
      func.call @str(%ctx, %p6) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %stats) : (!llvm.ptr, i64) -> ()
      %p7 = llvm.mlir.addressof @s_reported : !llvm.ptr
      func.call @str(%ctx, %p7) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %rep) : (!llvm.ptr, i64) -> ()
      %p8 = llvm.mlir.addressof @s_pages_hinted : !llvm.ptr
      func.call @str(%ctx, %p8) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %hint) : (!llvm.ptr, i64) -> ()
      %p9 = llvm.mlir.addressof @s_pages_in : !llvm.ptr
      func.call @str(%ctx, %p9) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %rounds) : (!llvm.ptr, i64) -> ()
      %p10 = llvm.mlir.addressof @s_rounds : !llvm.ptr
      func.call @str(%ctx, %p10) : (!llvm.ptr, !llvm.ptr) -> ()
      %routine = llvm.call @balloon_routine() : () -> i1
      scf.if %routine {
      } else {
        %po = llvm.mlir.addressof @s_balloon_off : !llvm.ptr
        func.call @str(%ctx, %po) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    scf.if %hasv {
      %bs = llvm.call @vmem_config(%c0) : (i64) -> i64
      %node = llvm.call @vmem_config(%c1) : (i64) -> i64
      %base = llvm.call @vmem_config(%c2) : (i64) -> i64
      %usable = llvm.call @vmem_config(%c4) : (i64) -> i64
      %usable_mib = arith.shrui %usable, %c20 : i64
      %bs_kib = arith.shrui %bs, %c10 : i64
      %p11 = llvm.mlir.addressof @s_vmem_region : !llvm.ptr
      func.call @str(%ctx, %p11) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @hex(%ctx, %base) : (!llvm.ptr, i64) -> ()
      %p12 = llvm.mlir.addressof @s_usable : !llvm.ptr
      func.call @str(%ctx, %p12) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %usable_mib) : (!llvm.ptr, i64) -> ()
      %p13 = llvm.mlir.addressof @s_mib_block : !llvm.ptr
      func.call @str(%ctx, %p13) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %bs_kib) : (!llvm.ptr, i64) -> ()
      %p14 = llvm.mlir.addressof @s_kib_node : !llvm.ptr
      func.call @str(%ctx, %p14) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %node) : (!llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      func.call @vmem_sizes(%ctx) : (!llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  // "vmem: plugged P MiB, requested R MiB".
  func.func private @vmem_sizes(%ctx: !llvm.ptr) {
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c20 = arith.constant 20 : i64
    %plugged = llvm.call @vmem_config(%c5) : (i64) -> i64
    %want = llvm.call @vmem_config(%c6) : (i64) -> i64
    %pm = arith.shrui %plugged, %c20 : i64
    %wm = arith.shrui %want, %c20 : i64
    %p15 = llvm.mlir.addressof @s_vmem_plugged : !llvm.ptr
    func.call @str(%ctx, %p15) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %pm) : (!llvm.ptr, i64) -> ()
    %p16 = llvm.mlir.addressof @s_mib_requested : !llvm.ptr
    func.call @str(%ctx, %p16) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %wm) : (!llvm.ptr, i64) -> ()
    %p17 = llvm.mlir.addressof @s_mib : !llvm.ptr
    func.call @str(%ctx, %p17) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // mem plug|unplug|state <addr> <blocks> (kind 0, 1, 2).
  func.func private @mem_range(%ctx: !llvm.ptr, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %max = arith.constant 65535 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %four = arith.cmpi eq, %argc, %c4 : i64
    %ap = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ea_v, %ea = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %ea_z = arith.constant 0 : i64
    %ea_ok = arith.cmpi eq, %ea, %ea_z : i64
    %ea_old = llvm.load %ap : !llvm.ptr -> i64
    %ea_s = arith.select %ea_ok, %ea_v, %ea_old : i64
    llvm.store %ea_s, %ap : i64, !llvm.ptr
    %nb:2 = func.call @arg_opt(%ctx, %c3, %c0, %c1, %max) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    %aok = arith.cmpi eq, %ea, %c0 : i64
    %k0 = arith.andi %four, %aok : i1
    %ok = arith.andi %k0, %nb#1 : i1
    cf.cond_br %ok, ^run, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_mem : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^run:
    %addr = llvm.load %ap : !llvm.ptr -> i64
    %is_plug = arith.cmpi eq, %kind, %c0 : i64
    %is_unplug = arith.cmpi eq, %kind, %c1 : i64
    cf.cond_br %is_plug, ^plug, ^other
  ^plug:
    %e0 = llvm.call @vmem_plug(%addr, %nb#0) : (i64, i64) -> i64
    %n0 = llvm.mlir.addressof @e_mem_plug : !llvm.ptr
    %d0 = llvm.mlir.addressof @s_plugged : !llvm.ptr
    cf.br ^done(%e0, %n0, %d0 : i64, !llvm.ptr, !llvm.ptr)
  ^other:
    cf.cond_br %is_unplug, ^unplug, ^state
  ^unplug:
    %e1 = llvm.call @vmem_unplug(%addr, %nb#0) : (i64, i64) -> i64
    %n1 = llvm.mlir.addressof @e_mem_unplug : !llvm.ptr
    %d1 = llvm.mlir.addressof @s_unplugged : !llvm.ptr
    cf.br ^done(%e1, %n1, %d1 : i64, !llvm.ptr, !llvm.ptr)
  ^state:
    %st = llvm.call @vmem_state(%addr, %nb#0) : (i64, i64) -> i64
    %bad = arith.cmpi slt, %st, %c0 : i64
    %n2 = llvm.mlir.addressof @e_mem_state : !llvm.ptr
    cf.cond_br %bad, ^fail(%st, %n2 : i64, !llvm.ptr), ^stated
  ^stated:
    %t0 = llvm.mlir.addressof @s_plugged2 : !llvm.ptr
    %t1 = llvm.mlir.addressof @s_unplugged2 : !llvm.ptr
    %t2 = llvm.mlir.addressof @s_mixed : !llvm.ptr
    %one = arith.cmpi eq, %st, %c1 : i64
    %two = arith.cmpi eq, %st, %c2 : i64
    %t01 = llvm.select %one, %t1, %t0 : i1, !llvm.ptr
    %t = llvm.select %two, %t2, %t01 : i1, !llvm.ptr
    func.call @str(%ctx, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^done(%e: i64, %what: !llvm.ptr, %verb: !llvm.ptr):
    %failed = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %failed, ^fail(%e, %what : i64, !llvm.ptr), ^report
  ^report:
    func.call @str(%ctx, %verb) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %nb#0) : (!llvm.ptr, i64) -> ()
    %p18 = llvm.mlir.addressof @s_blocks_at : !llvm.ptr
    func.call @str(%ctx, %p18) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %addr) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^fail(%fe: i64, %fw: !llvm.ptr):
    %rf = llvm.call @sh_fail(%ctx, %fw, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  }

  // "<label>v" pairs: str(label) then num(v).
  func.func private @kv(%ctx: !llvm.ptr, %label: !llvm.ptr, %v: i64) {
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %v) : (!llvm.ptr, i64) -> ()
    return
  }

  // mem pools: allocator accounting (header).
  func.func private @mem_pools(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %m0 = llvm.call @phys_stat(%c0) : (i64) -> i64
    %m1 = llvm.call @phys_stat(%c1) : (i64) -> i64
    %m2 = llvm.call @phys_stat(%c2) : (i64) -> i64
    %m3 = llvm.call @phys_stat(%c3) : (i64) -> i64
    %m4 = llvm.call @phys_stat(%c4) : (i64) -> i64
    %l0 = llvm.mlir.addressof @s_pool_phys : !llvm.ptr
    %l1 = llvm.mlir.addressof @s_pool_free : !llvm.ptr
    %l2 = llvm.mlir.addressof @s_pool_movpb : !llvm.ptr
    %l3 = llvm.mlir.addressof @s_pool_unmovpb : !llvm.ptr
    %l4 = llvm.mlir.addressof @s_pool_hot : !llvm.ptr
    func.call @kv(%ctx, %l0, %m0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %l1, %m1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %l2, %m2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %l3, %m3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %l4, %m4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    // Slab caches holding slabs.
    %nc = layout.constant @SLAB_CACHES
    scf.for %c = %c0 to %nc step %c1 : i64 {
      %slabs = llvm.call @slab_cache_stat(%c, %c4) : (i64, i64) -> i64
      %some = arith.cmpi sgt, %slabs, %c0 : i64
      scf.if %some {
        %name = llvm.call @slab_cache_name(%c) : (i64) -> !llvm.ptr
        %s0 = llvm.call @slab_cache_stat(%c, %c0) : (i64, i64) -> i64
        %s1 = llvm.call @slab_cache_stat(%c, %c1) : (i64, i64) -> i64
        %s2 = llvm.call @slab_cache_stat(%c, %c2) : (i64, i64) -> i64
        %s3 = llvm.call @slab_cache_stat(%c, %c3) : (i64, i64) -> i64
        %s5 = llvm.call @slab_cache_stat(%c, %c5) : (i64, i64) -> i64
        %s6 = llvm.call @slab_cache_stat(%c, %c6) : (i64, i64) -> i64
        %ls = llvm.mlir.addressof @s_pool_slab : !llvm.ptr
        func.call @str(%ctx, %ls) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @str(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
        %a0 = llvm.mlir.addressof @s_pool_stride : !llvm.ptr
        %a1 = llvm.mlir.addressof @s_pool_inuse : !llvm.ptr
        %a2 = llvm.mlir.addressof @s_pool_cached : !llvm.ptr
        %a3 = llvm.mlir.addressof @s_pool_free : !llvm.ptr
        %a4 = llvm.mlir.addressof @s_pool_slabs : !llvm.ptr
        %a5 = llvm.mlir.addressof @s_pool_bytes : !llvm.ptr
        %a6 = llvm.mlir.addressof @s_pool_meta : !llvm.ptr
        func.call @kv(%ctx, %a0, %s0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @kv(%ctx, %a1, %s1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @kv(%ctx, %a2, %s2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @kv(%ctx, %a3, %s3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @kv(%ctx, %a4, %slabs) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @kv(%ctx, %a5, %s5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @kv(%ctx, %a6, %s6) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
    }
    // TLSF variable-size pool.
    %t0 = llvm.call @var_stat(%c0) : (i64) -> i64
    %t2 = llvm.call @var_stat(%c2) : (i64) -> i64
    %t3 = llvm.call @var_stat(%c3) : (i64) -> i64
    %t4 = llvm.call @var_stat(%c4) : (i64) -> i64
    %t5 = llvm.call @var_stat(%c5) : (i64) -> i64
    %b0 = llvm.mlir.addressof @s_pool_tlsf : !llvm.ptr
    %b1 = llvm.mlir.addressof @s_pool_tused : !llvm.ptr
    %b2 = llvm.mlir.addressof @s_pool_blocks : !llvm.ptr
    %b3 = llvm.mlir.addressof @s_pool_tfree : !llvm.ptr
    %b4 = llvm.mlir.addressof @s_pool_meta : !llvm.ptr
    func.call @kv(%ctx, %b0, %t0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %b1, %t2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %b2, %t5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %b3, %t3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %b4, %t4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    // Scratch arenas.
    %r0 = llvm.call @arena_stat(%c0) : (i64) -> i64
    %r1 = llvm.call @arena_stat(%c1) : (i64) -> i64
    %r2 = llvm.call @arena_stat(%c2) : (i64) -> i64
    %d0 = llvm.mlir.addressof @s_pool_arena : !llvm.ptr
    %d1 = llvm.mlir.addressof @s_pool_held : !llvm.ptr
    %d2 = llvm.mlir.addressof @s_pool_trimmed : !llvm.ptr
    func.call @kv(%ctx, %d0, %r0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %d1, %r1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %d2, %r2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    // Per-CPU codec workspaces.
    %w0 = llvm.call @codec_ws_stat(%c0) : (i64) -> i64
    %w1 = llvm.call @codec_ws_stat(%c1) : (i64) -> i64
    %w2 = llvm.call @codec_ws_stat(%c2) : (i64) -> i64
    %w3 = llvm.call @codec_ws_stat(%c3) : (i64) -> i64
    %e0 = llvm.mlir.addressof @s_pool_codec : !llvm.ptr
    %e1 = llvm.mlir.addressof @s_pool_creuse : !llvm.ptr
    %e2 = llvm.mlir.addressof @s_pool_calloc : !llvm.ptr
    %e3 = llvm.mlir.addressof @s_pool_crel : !llvm.ptr
    func.call @kv(%ctx, %e0, %w2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %e1, %w0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %e2, %w1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %e3, %w3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    // Meshing pool.
    %h0 = llvm.call @mesh_stat(%c0) : (i64) -> i64
    %h1 = llvm.call @mesh_stat(%c1) : (i64) -> i64
    %h2 = llvm.call @mesh_stat(%c2) : (i64) -> i64
    %h3 = llvm.call @mesh_stat(%c3) : (i64) -> i64
    %h4 = llvm.call @mesh_stat(%c4) : (i64) -> i64
    %h5 = llvm.call @mesh_stat(%c5) : (i64) -> i64
    %g0 = llvm.mlir.addressof @s_pool_mesh : !llvm.ptr
    %g1 = llvm.mlir.addressof @s_pool_spans : !llvm.ptr
    %g2 = llvm.mlir.addressof @s_pool_live : !llvm.ptr
    %g3 = llvm.mlir.addressof @s_pool_meshes : !llvm.ptr
    %g4 = llvm.mlir.addressof @s_pool_reloc : !llvm.ptr
    %g5 = llvm.mlir.addressof @s_pool_saved : !llvm.ptr
    func.call @kv(%ctx, %g0, %h0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %g1, %h1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %g2, %h2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %g3, %h3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %g4, %h4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %g5, %h5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %bc = llvm.mlir.addressof @s_pool_bycls : !llvm.ptr
    func.call @str(%ctx, %bc) : (!llvm.ptr, !llvm.ptr) -> ()
    %mesh_nc = layout.constant @MESH_CLASSES
    scf.for %mc = %c0 to %mesh_nc step %c1 : i64 {
      %mk = arith.addi %mc, %c6 : i64
      %mf = llvm.call @mesh_stat(%mk) : (i64) -> i64
      %later = arith.cmpi ne, %mc, %c0 : i64
      scf.if %later {
        %slash = arith.constant 47 : i8
        func.call @chr(%ctx, %slash) : (!llvm.ptr, i8) -> ()
      }
      func.call @num(%ctx, %mf) : (!llvm.ptr, i64) -> ()
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    // Lifetime groups (mm/group.mlir), one TLSF pool each.
    %ngrp = layout.constant @GRP_COUNT
    scf.for %g = %c0 to %ngrp step %c1 : i64 {
      %grp_gp = llvm.call @grp_pool(%g) : (i64) -> !llvm.ptr
      %grp_q0 = llvm.call @tlsf_stat(%grp_gp, %c0) : (!llvm.ptr, i64) -> i64
      %grp_q2 = llvm.call @tlsf_stat(%grp_gp, %c2) : (!llvm.ptr, i64) -> i64
      %grp_q3 = llvm.call @tlsf_stat(%grp_gp, %c3) : (!llvm.ptr, i64) -> i64
      %grp_q5 = llvm.call @tlsf_stat(%grp_gp, %c5) : (!llvm.ptr, i64) -> i64
      %grp_l0 = llvm.mlir.addressof @s_pool_g0 : !llvm.ptr
      %grp_l1 = llvm.mlir.addressof @s_pool_g1 : !llvm.ptr
      %grp_l2 = llvm.mlir.addressof @s_pool_g2 : !llvm.ptr
      %grp_is0 = arith.cmpi eq, %g, %c0 : i64
      %grp_is1 = arith.cmpi eq, %g, %c1 : i64
      %grp_la = llvm.select %grp_is1, %grp_l1, %grp_l2 : i1, !llvm.ptr
      %grp_lab = llvm.select %grp_is0, %grp_l0, %grp_la : i1, !llvm.ptr
      %grp_u1 = llvm.mlir.addressof @s_pool_tused : !llvm.ptr
      %grp_u2 = llvm.mlir.addressof @s_pool_blocks : !llvm.ptr
      %grp_u3 = llvm.mlir.addressof @s_pool_tfree : !llvm.ptr
      func.call @kv(%ctx, %grp_lab, %grp_q0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @kv(%ctx, %grp_u1, %grp_q2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @kv(%ctx, %grp_u2, %grp_q5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @kv(%ctx, %grp_u3, %grp_q3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    // The decoded image cache and its reclamation domain.
    %c7 = arith.constant 7 : i64
    %i0 = llvm.call @imgc_stat(%c0) : (i64) -> i64
    %i1 = llvm.call @imgc_stat(%c1) : (i64) -> i64
    %i2 = llvm.call @imgc_stat(%c2) : (i64) -> i64
    %i3 = llvm.call @imgc_stat(%c3) : (i64) -> i64
    %i4 = llvm.call @imgc_stat(%c4) : (i64) -> i64
    %i5 = llvm.call @imgc_stat(%c5) : (i64) -> i64
    %i6 = llvm.call @imgc_stat(%c6) : (i64) -> i64
    %i7 = llvm.call @imgc_stat(%c7) : (i64) -> i64
    %j0 = llvm.mlir.addressof @s_pool_imgc : !llvm.ptr
    %j1 = llvm.mlir.addressof @s_pool_ibytes : !llvm.ptr
    %j2 = llvm.mlir.addressof @s_pool_hits : !llvm.ptr
    %j3 = llvm.mlir.addressof @s_pool_misses : !llvm.ptr
    %j4 = llvm.mlir.addressof @s_pool_evicted : !llvm.ptr
    %j5 = llvm.mlir.addressof @s_pool_retired : !llvm.ptr
    %j6 = llvm.mlir.addressof @s_pool_freed : !llvm.ptr
    %j7 = llvm.mlir.addressof @s_pool_era : !llvm.ptr
    func.call @kv(%ctx, %j0, %i0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %j1, %i1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %j2, %i2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %j3, %i3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %j4, %i4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %j5, %i5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %j6, %i6) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %j7, %i7) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // mem check: the page allocator's free-list audit (header).
  func.func private @mem_check(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bad = llvm.call @phys_check(%bp, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %blocks = llvm.load %bp : !llvm.ptr -> i64
    %pages = llvm.load %pp : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %bad, %c0 : i64
    %lp = llvm.mlir.addressof @s_check_pages : !llvm.ptr
    cf.cond_br %ok, ^good, ^fail
  ^good:
    %lo = llvm.mlir.addressof @s_check_ok : !llvm.ptr
    func.call @kv(%ctx, %lo, %blocks) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %lp, %pages) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^fail:
    %lb = llvm.mlir.addressof @s_check_bad : !llvm.ptr
    %li = llvm.mlir.addressof @s_check_incons : !llvm.ptr
    func.call @kv(%ctx, %lb, %bad) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %li, %blocks) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @kv(%ctx, %lp, %pages) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c1 : i64
  }

  func.func @sh_cmd_mem(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %bare = arith.cmpi eq, %argc, %c1 : i64
    %two = arith.cmpi eq, %argc, %c2 : i64
    cf.cond_br %bare, ^show, ^sub
  ^show:
    %rs = func.call @mem_show(%ctx) : (!llvm.ptr) -> i64
    return %rs : i64
  ^sub:
    %w_plug = llvm.mlir.addressof @w_plug : !llvm.ptr
    %w_unplug = llvm.mlir.addressof @w_unplug : !llvm.ptr
    %w_state = llvm.mlir.addressof @w_state : !llvm.ptr
    %w_all = llvm.mlir.addressof @w_unplug_all : !llvm.ptr
    %w_resize = llvm.mlir.addressof @w_resize : !llvm.ptr
    %w_pools = llvm.mlir.addressof @w_pools : !llvm.ptr
    %is_pools0 = llvm.call @sh_arg_is(%ctx, %c1, %w_pools) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is_plug = llvm.call @sh_arg_is(%ctx, %c1, %w_plug) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is_unplug = llvm.call @sh_arg_is(%ctx, %c1, %w_unplug) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is_state = llvm.call @sh_arg_is(%ctx, %c1, %w_state) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is_all0 = llvm.call @sh_arg_is(%ctx, %c1, %w_all) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is_resize0 = llvm.call @sh_arg_is(%ctx, %c1, %w_resize) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is_all = arith.andi %is_all0, %two : i1
    %is_resize = arith.andi %is_resize0, %two : i1
    %kind0 = arith.select %is_unplug, %c1, %c0 : i64
    %kind = arith.select %is_state, %c2, %kind0 : i64
    %p0 = arith.ori %is_plug, %is_unplug : i1
    %ranged = arith.ori %p0, %is_state : i1
    cf.cond_br %ranged, ^range, ^t1
  ^range:
    %rr = func.call @mem_range(%ctx, %kind) : (!llvm.ptr, i64) -> i64
    return %rr : i64
  ^t1:
    cf.cond_br %is_all, ^all, ^t2
  ^all:
    %ea = llvm.call @vmem_unplug_all() : () -> i64
    %fa = arith.cmpi ne, %ea, %c0 : i64
    cf.cond_br %fa, ^fail_all, ^ok_all
  ^fail_all:
    %f19 = llvm.mlir.addressof @e_mem_unplug_all : !llvm.ptr
    %ra = llvm.call @sh_fail(%ctx, %f19, %ea) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %ra : i64
  ^ok_all:
    %p20 = llvm.mlir.addressof @s_unplugged_every_block : !llvm.ptr
    func.call @str(%ctx, %p20) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^t2:
    cf.cond_br %is_resize, ^resize, ^t3
  ^t3:
    %is_pools = arith.andi %is_pools0, %two : i1
    cf.cond_br %is_pools, ^pools, ^t4
  ^pools:
    %rp = func.call @mem_pools(%ctx) : (!llvm.ptr) -> i64
    return %rp : i64
  ^t4:
    %w_check = llvm.mlir.addressof @w_check : !llvm.ptr
    %is_check0 = llvm.call @sh_arg_is(%ctx, %c1, %w_check) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is_check = arith.andi %is_check0, %two : i1
    cf.cond_br %is_check, ^check, ^usage
  ^check:
    %rc = func.call @mem_check(%ctx) : (!llvm.ptr) -> i64
    return %rc : i64
  ^resize:
    %er = llvm.call @vmem_resize() : () -> i64
    %fr = arith.cmpi ne, %er, %c0 : i64
    cf.cond_br %fr, ^fail_resize, ^ok_resize
  ^fail_resize:
    %f21 = llvm.mlir.addressof @e_mem_resize : !llvm.ptr
    %rz = llvm.call @sh_fail(%ctx, %f21, %er) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rz : i64
  ^ok_resize:
    func.call @vmem_sizes(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_mem : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  }

  //===-- rtc ---------------------------------------------------------------===//

  // Wall time at which the alarm callback ran (0: not yet).  A global, not
  // the waiting stage's stack: a callback racing the disable after a
  // timeout still writes valid memory.
  llvm.mlir.global internal @alarm_at(0 : i64) {alignment = 8 : i64} : i64

  // Alarm callback (interrupt context).
  func.func private @alarm_cb(%at: !llvm.ptr) {
    %w = llvm.call @rtc_wall_ns() : () -> i64
    llvm.store %w, %at atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func private @rtc_show(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c1000 = arith.constant 1000 : i64
    %c1e6 = arith.constant 1000000 : i64
    %eopnotsupp = arith.constant -95 : i64
    %n = llvm.call @rtc_clocks() : () -> i64
    %none = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %none, ^nodev, ^list
  ^nodev:
    %f22 = llvm.mlir.addressof @e_rtc : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %f22, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^list:
    %wall = llvm.call @rtc_wall_clock() : () -> i64
    %ty_utc = llvm.mlir.addressof @ty_utc : !llvm.ptr
    %ty_tai = llvm.mlir.addressof @ty_tai : !llvm.ptr
    %ty_mono = llvm.mlir.addressof @ty_monotonic : !llvm.ptr
    %ty_sm = llvm.mlir.addressof @ty_utc_smeared : !llvm.ptr
    %ty_msm = llvm.mlir.addressof @ty_utc_maybe_smeared : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p23 = llvm.mlir.addressof @s_clock : !llvm.ptr
      func.call @str(%ctx, %p23) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %i) : (!llvm.ptr, i64) -> ()
      %p24 = llvm.mlir.addressof @s_colon : !llvm.ptr
      func.call @str(%ctx, %p24) : (!llvm.ptr, !llvm.ptr) -> ()
      %t = llvm.call @rtc_clock_type(%i) : (i64) -> i64
      %tbad = arith.cmpi slt, %t, %c0 : i64
      scf.if %tbad {
        func.call @err(%ctx, %t) : (!llvm.ptr, i64) -> ()
      } else {
        %is0 = arith.cmpi eq, %t, %c0 : i64
        %is1 = arith.cmpi eq, %t, %c1 : i64
        %is2 = arith.cmpi eq, %t, %c2 : i64
        %is3 = arith.cmpi eq, %t, %c3 : i64
        %is4 = arith.cmpi eq, %t, %c4 : i64
        %known0 = arith.ori %is0, %is1 : i1
        %known1 = arith.ori %known0, %is2 : i1
        %known2 = arith.ori %known1, %is3 : i1
        %known = arith.ori %known2, %is4 : i1
        %n1 = llvm.select %is1, %ty_tai, %ty_utc : i1, !llvm.ptr
        %n2 = llvm.select %is2, %ty_mono, %n1 : i1, !llvm.ptr
        %n3 = llvm.select %is3, %ty_sm, %n2 : i1, !llvm.ptr
        %name = llvm.select %is4, %ty_msm, %n3 : i1, !llvm.ptr
        scf.if %known {
          func.call @str(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
        } else {
          %p25 = llvm.mlir.addressof @s_type : !llvm.ptr
          func.call @str(%ctx, %p25) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %t) : (!llvm.ptr, i64) -> ()
        }
        %sp = arith.constant 32 : i8
        func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
        %v = llvm.call @rtc_read(%i) : (i64) -> i64
        %vbad = arith.cmpi slt, %v, %c0 : i64
        scf.if %vbad {
          func.call @err(%ctx, %v) : (!llvm.ptr, i64) -> ()
        } else {
          scf.if %is2 {
            %ms = arith.divui %v, %c1e6 : i64
            %x = llvm.call @sh_putfrac(%ctx, %ms, %c1000, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
            %p26 = llvm.mlir.addressof @s_s : !llvm.ptr
            func.call @str(%ctx, %p26) : (!llvm.ptr, !llvm.ptr) -> ()
          } else {
            func.call @civil(%ctx, %v) : (!llvm.ptr, i64) -> ()
          }
        }
      }
      %isw = arith.cmpi eq, %i, %wall : i64
      scf.if %isw {
        %p27 = llvm.mlir.addressof @s_wall_clock : !llvm.ptr
        func.call @str(%ctx, %p27) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    %out = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ea = llvm.call @rtc_alarm_read(%out) : (!llvm.ptr) -> i64
    %p28 = llvm.mlir.addressof @s_alarm : !llvm.ptr
    func.call @str(%ctx, %p28) : (!llvm.ptr, !llvm.ptr) -> ()
    %unsup = arith.cmpi eq, %ea, %eopnotsupp : i64
    %abad = arith.cmpi slt, %ea, %c0 : i64
    scf.if %unsup {
      %p29 = llvm.mlir.addressof @s_not_supported : !llvm.ptr
      func.call @str(%ctx, %p29) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      scf.if %abad {
        func.call @err(%ctx, %ea) : (!llvm.ptr, i64) -> ()
      } else {
        %at = llvm.load %out {alignment = 8 : i64} : !llvm.ptr -> i64
        %enp = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %en = llvm.load %enp {alignment = 8 : i64} : !llvm.ptr -> i64
        %on = arith.cmpi ne, %en, %c0 : i64
        scf.if %on {
          func.call @civil(%ctx, %at) : (!llvm.ptr, i64) -> ()
          %p30 = llvm.mlir.addressof @s_enabled : !llvm.ptr
          func.call @str(%ctx, %p30) : (!llvm.ptr, !llvm.ptr) -> ()
        } else {
          %p31 = llvm.mlir.addressof @s_disabled : !llvm.ptr
          func.call @str(%ctx, %p31) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      }
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // rtc alarm <seconds>: set, wait for the callback, report its lateness.
  func.func private @rtc_alarm_wait(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c1000 = arith.constant 1000 : i64
    %c1e6 = arith.constant 1000000 : i64
    %c1e9 = arith.constant 1000000000 : i64
    %day = arith.constant 86400 : i64
    %etimedout = arith.constant -110 : i64
    %s:2 = func.call @arg_opt(%ctx, %c2, %c0, %c0, %day) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    cf.cond_br %s#1, ^arm, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_rtc : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^arm:
    %what = llvm.mlir.addressof @e_rtc_alarm : !llvm.ptr
    %g = llvm.mlir.addressof @alarm_at : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %w0 = llvm.call @rtc_wall_ns() : () -> i64
    %nowall = arith.cmpi slt, %w0, %c0 : i64
    cf.cond_br %nowall, ^fail(%w0 : i64), ^set
  ^set:
    %ahead = arith.muli %s#0, %c1e9 : i64
    %t = arith.addi %w0, %ahead : i64
    %cb = work.fn_addr @alarm_cb
    %e = llvm.call @rtc_set_alarm(%t, %cb, %g) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    %eset = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %eset, ^fail(%e : i64), ^wait
  ^wait:
    %m0 = llvm.call @monotonic_ns() : () -> i64
    %m1 = arith.addi %m0, %ahead : i64
    %deadline = arith.addi %m1, %c1e9 : i64
    %fired = scf.while (%x = %c0) : (i64) -> i64 {
      %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %pending = arith.cmpi eq, %v, %c0 : i64
      %intime = arith.cmpi slt, %now, %deadline : i64
      %more = arith.andi %pending, %intime : i1
      scf.condition(%more) %v : i64
    } do {
    ^bb0(%v2: i64):
      %z = llvm.call @sleep_ns(%c1e6) : (i64) -> i1
      scf.yield %v2 : i64
    }
    %missed = arith.cmpi eq, %fired, %c0 : i64
    cf.cond_br %missed, ^timeout, ^report
  ^timeout:
    %d = llvm.call @rtc_alarm_disable() : () -> i64
    cf.br ^fail(%etimedout : i64)
  ^report:
    %late = arith.subi %fired, %t : i64
    %late_us = arith.divsi %late, %c1000 : i64
    %p32 = llvm.mlir.addressof @s_alarm_fired : !llvm.ptr
    func.call @str(%ctx, %p32) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @inum(%ctx, %late_us) : (!llvm.ptr, i64) -> ()
    %p33 = llvm.mlir.addressof @s_us_after_its_time : !llvm.ptr
    func.call @str(%ctx, %p33) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^fail(%fe: i64):
    %rf = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  }

  func.func @sh_cmd_rtc(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %bare = arith.cmpi eq, %argc, %c1 : i64
    cf.cond_br %bare, ^show, ^sub
  ^show:
    %rs = func.call @rtc_show(%ctx) : (!llvm.ptr) -> i64
    return %rs : i64
  ^sub:
    %w_alarm = llvm.mlir.addressof @w_alarm : !llvm.ptr
    %w_off = llvm.mlir.addressof @w_off : !llvm.ptr
    %three = arith.cmpi eq, %argc, %c3 : i64
    %alarm = llvm.call @sh_arg_is(%ctx, %c1, %w_alarm) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %off = llvm.call @sh_arg_is(%ctx, %c2, %w_off) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ok = arith.andi %three, %alarm : i1
    cf.cond_br %ok, ^alarm, ^usage
  ^alarm:
    cf.cond_br %off, ^disable, ^set
  ^set:
    %rw = func.call @rtc_alarm_wait(%ctx) : (!llvm.ptr) -> i64
    return %rw : i64
  ^disable:
    %e = llvm.call @rtc_alarm_disable() : () -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^fail, ^done
  ^fail:
    %f34 = llvm.mlir.addressof @e_rtc_alarm : !llvm.ptr
    %rf = llvm.call @sh_fail(%ctx, %f34, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  ^done:
    %p35 = llvm.mlir.addressof @s_alarm_disabled : !llvm.ptr
    func.call @str(%ctx, %p35) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_rtc : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  }

  //===-- snd ---------------------------------------------------------------===//

  func.func private @snd_show(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %enodev = arith.constant -19 : i64
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^show, ^nodev
  ^nodev:
    %f36 = llvm.mlir.addressof @e_snd : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %f36, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^show:
    %jacks = llvm.call @snd_config(%c0) : (i64) -> i64
    %streams = llvm.call @snd_config(%c1) : (i64) -> i64
    %chmaps = llvm.call @snd_config(%c2) : (i64) -> i64
    %p37 = llvm.mlir.addressof @s_snd_streams : !llvm.ptr
    func.call @str(%ctx, %p37) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %streams) : (!llvm.ptr, i64) -> ()
    %p38 = llvm.mlir.addressof @s_jacks : !llvm.ptr
    func.call @str(%ctx, %p38) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %jacks) : (!llvm.ptr, i64) -> ()
    %p39 = llvm.mlir.addressof @s_chmaps : !llvm.ptr
    func.call @str(%ctx, %p39) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %chmaps) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %d_out = llvm.mlir.addressof @d_output : !llvm.ptr
    %d_in = llvm.mlir.addressof @d_input : !llvm.ptr
    %info = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %streams step %c1 : i64 {
      %p40 = llvm.mlir.addressof @s_stream : !llvm.ptr
      func.call @str(%ctx, %p40) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %i) : (!llvm.ptr, i64) -> ()
      %p41 = llvm.mlir.addressof @s_colon : !llvm.ptr
      func.call @str(%ctx, %p41) : (!llvm.ptr, !llvm.ptr) -> ()
      %e = llvm.call @snd_pcm_info(%i, %info) : (i64, !llvm.ptr) -> i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      scf.if %bad {
        func.call @err(%ctx, %e) : (!llvm.ptr, i64) -> ()
      } else {
        %dir = layout.load %info, @snd_pcm_info::@direction : !llvm.ptr -> i8
        %z8 = arith.constant 0 : i8
        %isout = arith.cmpi eq, %dir, %z8 : i8
        %dn = llvm.select %isout, %d_out, %d_in : i1, !llvm.ptr
        func.call @str(%ctx, %dn) : (!llvm.ptr, !llvm.ptr) -> ()
        %cmin8 = layout.load %info, @snd_pcm_info::@channels_min : !llvm.ptr -> i8
        %cmax8 = layout.load %info, @snd_pcm_info::@channels_max : !llvm.ptr -> i8
        %cmin = arith.extui %cmin8 : i8 to i64
        %cmax = arith.extui %cmax8 : i8 to i64
        %formats = layout.load %info, @snd_pcm_info::@formats : !llvm.ptr -> i64
        %rates = layout.load %info, @snd_pcm_info::@rates : !llvm.ptr -> i64
        %p42 = llvm.mlir.addressof @s_channels : !llvm.ptr
        func.call @str(%ctx, %p42) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %cmin) : (!llvm.ptr, i64) -> ()
        %p43 = llvm.mlir.addressof @s_dash : !llvm.ptr
        func.call @str(%ctx, %p43) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %cmax) : (!llvm.ptr, i64) -> ()
        %p44 = llvm.mlir.addressof @s_formats : !llvm.ptr
        func.call @str(%ctx, %p44) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @hex(%ctx, %formats) : (!llvm.ptr, i64) -> ()
        %p45 = llvm.mlir.addressof @s_rates : !llvm.ptr
        func.call @str(%ctx, %p45) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @hex(%ctx, %rates) : (!llvm.ptr, i64) -> ()
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    scf.for %j = %c0 to %jacks step %c1 : i64 {
      %p46 = llvm.mlir.addressof @s_jack : !llvm.ptr
      func.call @str(%ctx, %p46) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %j) : (!llvm.ptr, i64) -> ()
      %p47 = llvm.mlir.addressof @s_colon : !llvm.ptr
      func.call @str(%ctx, %p47) : (!llvm.ptr, !llvm.ptr) -> ()
      %e = llvm.call @snd_jack_info(%j, %info) : (i64, !llvm.ptr) -> i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      scf.if %bad {
        func.call @err(%ctx, %e) : (!llvm.ptr, i64) -> ()
      } else {
        %on = llvm.call @snd_jack_connected(%j) : (i64) -> i1
        %j_on = llvm.mlir.addressof @j_connected : !llvm.ptr
        %j_off = llvm.mlir.addressof @j_disconnected : !llvm.ptr
        %jn = llvm.select %on, %j_on, %j_off : i1, !llvm.ptr
        func.call @str(%ctx, %jn) : (!llvm.ptr, !llvm.ptr) -> ()
        %defconf32 = layout.load %info, @snd_jack_info::@hda_reg_defconf : !llvm.ptr -> i32
        %defconf = arith.extui %defconf32 : i32 to i64
        %p48 = llvm.mlir.addressof @s_defconf : !llvm.ptr
        func.call @str(%ctx, %p48) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @hex(%ctx, %defconf) : (!llvm.ptr, i64) -> ()
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    scf.for %m = %c0 to %chmaps step %c1 : i64 {
      %p49 = llvm.mlir.addressof @s_chmap : !llvm.ptr
      func.call @str(%ctx, %p49) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %m) : (!llvm.ptr, i64) -> ()
      %p50 = llvm.mlir.addressof @s_colon : !llvm.ptr
      func.call @str(%ctx, %p50) : (!llvm.ptr, !llvm.ptr) -> ()
      %e = llvm.call @snd_chmap_info(%m, %info) : (i64, !llvm.ptr) -> i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      scf.if %bad {
        func.call @err(%ctx, %e) : (!llvm.ptr, i64) -> ()
      } else {
        %dir = layout.load %info, @snd_chmap_info::@direction : !llvm.ptr -> i8
        %z8 = arith.constant 0 : i8
        %isout = arith.cmpi eq, %dir, %z8 : i8
        %dn = llvm.select %isout, %d_out, %d_in : i1, !llvm.ptr
        func.call @str(%ctx, %dn) : (!llvm.ptr, !llvm.ptr) -> ()
        %ch8 = layout.load %info, @snd_chmap_info::@channels : !llvm.ptr -> i8
        %ch0 = arith.extui %ch8 : i8 to i64
        %c18 = arith.constant 18 : i64
        %ch = arith.minui %ch0, %c18 : i64
        %p51 = llvm.mlir.addressof @s_positions : !llvm.ptr
        func.call @str(%ctx, %p51) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.for %k = %c0 to %ch step %c1 : i64 {
          %pp = layout.addr %info, @snd_chmap_info::@positions[%k] : !llvm.ptr
          %p8 = llvm.load %pp : !llvm.ptr -> i8
          %pos = arith.extui %p8 : i8 to i64
          %sp = arith.constant 32 : i8
          func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
          func.call @num(%ctx, %pos) : (!llvm.ptr, i64) -> ()
        }
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    %ctls = func.call @snd_ctl_list(%ctx) : (!llvm.ptr) -> i64
    %ev0 = llvm.call @snd_event_count(%c0) : (i64) -> i64
    %ev1 = llvm.call @snd_event_count(%c1) : (i64) -> i64
    %ev2 = llvm.call @snd_event_count(%c2) : (i64) -> i64
    %ev3 = llvm.call @snd_event_count(%c3) : (i64) -> i64
    %p52 = llvm.mlir.addressof @s_events_jack_connected : !llvm.ptr
    func.call @str(%ctx, %p52) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %ev0) : (!llvm.ptr, i64) -> ()
    %p53 = llvm.mlir.addressof @s_disconnected : !llvm.ptr
    func.call @str(%ctx, %p53) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %ev1) : (!llvm.ptr, i64) -> ()
    %p54 = llvm.mlir.addressof @s_period_elapsed : !llvm.ptr
    func.call @str(%ctx, %p54) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %ev2) : (!llvm.ptr, i64) -> ()
    %p55 = llvm.mlir.addressof @s_xrun : !llvm.ptr
    func.call @str(%ctx, %p55) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %ev3) : (!llvm.ptr, i64) -> ()
    %c4 = arith.constant 4 : i64
    %ev4 = llvm.call @snd_event_count(%c4) : (i64) -> i64
    %pcn = llvm.mlir.addressof @s_control : !llvm.ptr
    func.call @str(%ctx, %pcn) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %ev4) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Entry `i` (16-byte slots) of a name table.
  func.func private @slot16(%tab: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c16 = arith.constant 16 : i64
    %o = arith.muli %i, %c16 : i64
    %p = llvm.getelementptr %tab[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // One control element line (format: file header).  0 or the error,
  // printed in its place.
  func.func private @snd_ctl_line(%ctx: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c44 = arith.constant 44 : i64
    %p0 = llvm.mlir.addressof @s_ctl : !llvm.ptr
    func.call @str(%ctx, %p0) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %id) : (!llvm.ptr, i64) -> ()
    %pc = llvm.mlir.addressof @s_colon : !llvm.ptr
    func.call @str(%ctx, %pc) : (!llvm.ptr, !llvm.ptr) -> ()
    %info = llvm.alloca %c12 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = llvm.call @snd_ctl_info(%id, %info) : (i64, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^fail(%e : i64), ^info
  ^info:
    %name = layout.addr %info, @snd_ctl_info::@name : !llvm.ptr
    func.call @bytes(%ctx, %name, %c44, %c44) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %t32 = layout.load %info, @snd_ctl_info::@type : !llvm.ptr -> i32
    %r32 = layout.load %info, @snd_ctl_info::@role : !llvm.ptr -> i32
    %a32 = layout.load %info, @snd_ctl_info::@access : !llvm.ptr -> i32
    %n32 = layout.load %info, @snd_ctl_info::@count : !llvm.ptr -> i32
    %type = arith.extui %t32 : i32 to i64
    %role = arith.extui %r32 : i32 to i64
    %acc = arith.extui %a32 : i32 to i64
    %count = arith.extui %n32 : i32 to i64
    %tt = llvm.mlir.addressof @ctl_types : !llvm.ptr
    %tr = llvm.mlir.addressof @ctl_roles : !llvm.ptr
    %ta = llvm.mlir.addressof @ctl_access : !llvm.ptr
    %tk = arith.cmpi ule, %type, %c5 : i64
    %rk = arith.cmpi ule, %role, %c3 : i64
    %ti = arith.select %tk, %type, %c0 : i64
    %ri = arith.select %rk, %role, %c0 : i64
    %tn = func.call @slot16(%tt, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
    %rn = func.call @slot16(%tr, %ri) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @str(%ctx, %tn) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @str(%ctx, %rn) : (!llvm.ptr, !llvm.ptr) -> ()
    %pa = llvm.mlir.addressof @s_access : !llvm.ptr
    func.call @str(%ctx, %pa) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.for %b = %c0 to %c7 step %c1 : i64 {
      %x = arith.shrui %acc, %b : i64
      %y = arith.andi %x, %c1 : i64
      %on = arith.cmpi ne, %y, %c0 : i64
      scf.if %on {
        %an = func.call @slot16(%ta, %b) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @str(%ctx, %an) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    %val = layout.addr %info, @snd_ctl_info::@value : !llvm.ptr
    %isint = arith.cmpi eq, %type, %c1 : i64
    %isint64 = arith.cmpi eq, %type, %c2 : i64
    %isenum = arith.cmpi eq, %type, %c3 : i64
    %isbytes = arith.cmpi eq, %type, %c4 : i64
    %isiec = arith.cmpi eq, %type, %c5 : i64
    %prg = llvm.mlir.addressof @s_range : !llvm.ptr
    %pdd = llvm.mlir.addressof @s_dotdot : !llvm.ptr
    %psl = llvm.mlir.addressof @s_slash : !llvm.ptr
    scf.if %isint {
      %mn32 = layout.load %val, @snd_ctl_int::@min : !llvm.ptr -> i32
      %mx32 = layout.load %val, @snd_ctl_int::@max : !llvm.ptr -> i32
      %st32 = layout.load %val, @snd_ctl_int::@step : !llvm.ptr -> i32
      %mn = arith.extsi %mn32 : i32 to i64
      %mx = arith.extsi %mx32 : i32 to i64
      %st = arith.extsi %st32 : i32 to i64
      func.call @str(%ctx, %prg) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @inum(%ctx, %mn) : (!llvm.ptr, i64) -> ()
      func.call @str(%ctx, %pdd) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @inum(%ctx, %mx) : (!llvm.ptr, i64) -> ()
      func.call @str(%ctx, %psl) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @inum(%ctx, %st) : (!llvm.ptr, i64) -> ()
    }
    scf.if %isint64 {
      %mn = layout.load %val, @snd_ctl_int64::@min : !llvm.ptr -> i64
      %mx = layout.load %val, @snd_ctl_int64::@max : !llvm.ptr -> i64
      %st = layout.load %val, @snd_ctl_int64::@step : !llvm.ptr -> i64
      func.call @str(%ctx, %prg) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @inum(%ctx, %mn) : (!llvm.ptr, i64) -> ()
      func.call @str(%ctx, %pdd) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @inum(%ctx, %mx) : (!llvm.ptr, i64) -> ()
      func.call @str(%ctx, %psl) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @inum(%ctx, %st) : (!llvm.ptr, i64) -> ()
    }
    // Enumerated: the item names (kept for the value).
    %ni32 = llvm.load %val : !llvm.ptr -> i32
    %nitems0 = arith.extui %ni32 : i32 to i64
    %nitems = arith.select %isenum, %nitems0, %c0 : i64
    %ibytes0 = arith.muli %nitems, %c44 : i64
    %ibytes = arith.maxui %ibytes0, %c44 : i64
    %items = llvm.call @alloc_zeroed(%ibytes) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %noitems = llvm.icmp "eq" %items, %z : !llvm.ptr
    %enomem = arith.constant -12 : i64
    cf.cond_br %noitems, ^fail(%enomem : i64), ^names
  ^names:
    %ne = scf.if %isenum -> (i64) {
      %g = llvm.call @snd_ctl_enum_items(%id, %items, %nitems) : (i64, !llvm.ptr, i64) -> i64
      %gok = arith.cmpi sge, %g, %c0 : i64
      scf.if %gok {
        %pit = llvm.mlir.addressof @s_items : !llvm.ptr
        func.call @str(%ctx, %pit) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.for %k = %c0 to %nitems step %c1 : i64 {
          %notfirst = arith.cmpi ne, %k, %c0 : i64
          scf.if %notfirst {
            %pb = llvm.mlir.addressof @s_bar : !llvm.ptr
            func.call @str(%ctx, %pb) : (!llvm.ptr, !llvm.ptr) -> ()
          }
          %o = arith.muli %k, %c44 : i64
          %ip = llvm.getelementptr %items[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          func.call @bytes(%ctx, %ip, %c44, %c44) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        }
      }
      %ge = arith.select %gok, %c0, %g : i64
      scf.yield %ge : i64
    } else {
      scf.yield %c0 : i64
    }
    %nebad = arith.cmpi ne, %ne, %c0 : i64
    cf.cond_br %nebad, ^fail_items(%ne : i64), ^value
  ^value:
    %vbuf = llvm.alloca %c1 x !llvm.array<64 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %re = llvm.call @snd_ctl_read(%id, %vbuf) : (i64, !llvm.ptr) -> i64
    %rbad = arith.cmpi ne, %re, %c0 : i64
    cf.cond_br %rbad, ^fail_items(%re : i64), ^show
  ^show:
    %pv = llvm.mlir.addressof @s_value : !llvm.ptr
    func.call @str(%ctx, %pv) : (!llvm.ptr, !llvm.ptr) -> ()
    %c128 = arith.constant 128 : i64
    %c512 = arith.constant 512 : i64
    %c64 = arith.constant 64 : i64
    %cap0 = arith.select %isint64, %c64, %c128 : i64
    %cap = arith.select %isbytes, %c512, %cap0 : i64
    %members0 = arith.minui %count, %cap : i64
    %members = arith.select %isiec, %c0, %members0 : i64
    %sp = arith.constant 32 : i8
    scf.if %isbytes {
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
    }
    scf.for %k = %c0 to %members step %c1 : i64 {
      scf.if %isbytes {
        %bp = llvm.getelementptr %vbuf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b8 = llvm.load %bp : !llvm.ptr -> i8
        %bv = arith.extui %b8 : i8 to i64
        %hexpad1 = llvm.call @sh_puthexpad(%ctx, %bv, %c2) : (!llvm.ptr, i64, i64) -> i64
      } else {
        func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
        %v = scf.if %isint64 -> (i64) {
          %qp = llvm.getelementptr %vbuf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %q = llvm.load %qp : !llvm.ptr -> i64
          scf.yield %q : i64
        } else {
          %wp = llvm.getelementptr %vbuf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %w = llvm.load %wp : !llvm.ptr -> i32
          %ws = arith.extsi %w : i32 to i64
          scf.yield %ws : i64
        }
        func.call @inum(%ctx, %v) : (!llvm.ptr, i64) -> ()
        %inr = arith.cmpi ult, %v, %nitems : i64
        %named = arith.andi %isenum, %inr : i1
        scf.if %named {
          %pl = llvm.mlir.addressof @s_lparen : !llvm.ptr
          func.call @str(%ctx, %pl) : (!llvm.ptr, !llvm.ptr) -> ()
          %o = arith.muli %v, %c44 : i64
          %ip = llvm.getelementptr %items[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          func.call @bytes(%ctx, %ip, %c44, %c44) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
          %pr = llvm.mlir.addressof @s_rparen : !llvm.ptr
          func.call @str(%ctx, %pr) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      }
    }
    llvm.call @free(%items) : (!llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^fail_items(%fe: i64):
    llvm.call @free(%items) : (!llvm.ptr) -> ()
    cf.br ^fail(%fe : i64)
  ^fail(%x: i64):
    %sp2 = arith.constant 32 : i8
    func.call @chr(%ctx, %sp2) : (!llvm.ptr, i8) -> ()
    func.call @err(%ctx, %x) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %x : i64
  }

  // Every control element line; the first error, or 0.
  func.func private @snd_ctl_list(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %n = llvm.call @snd_config(%c3) : (i64) -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %e = func.call @snd_ctl_line(%ctx, %i) : (!llvm.ptr, i64) -> i64
      %first = arith.cmpi eq, %acc, %c0 : i64
      %x = arith.select %first, %e, %acc : i64
      scf.yield %x : i64
    }
    return %r : i64
  }


  // snd ctl <id> <value>...: one value per member, or one for all
  // (boolean, integer, integer64, enumerated); then the control's line.
  func.func private @snd_ctl_set(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %what = llvm.mlir.addressof @e_snd_ctl : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %ido = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ie_v, %ie = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %ie_z = arith.constant 0 : i64
    %ie_ok = arith.cmpi eq, %ie, %ie_z : i64
    %ie_old = llvm.load %ido : !llvm.ptr -> i64
    %ie_s = arith.select %ie_ok, %ie_v, %ie_old : i64
    llvm.store %ie_s, %ido : i64, !llvm.ptr
    %id = llvm.load %ido : !llvm.ptr -> i64
    %iok = arith.cmpi eq, %ie, %c0 : i64
    cf.cond_br %iok, ^info, ^usage
  ^info:
    %info = llvm.alloca %c12 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = llvm.call @snd_ctl_info(%id, %info) : (i64, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^fail(%e : i64), ^kind
  ^kind:
    %t32 = layout.load %info, @snd_ctl_info::@type : !llvm.ptr -> i32
    %n32 = layout.load %info, @snd_ctl_info::@count : !llvm.ptr -> i32
    %type = arith.extui %t32 : i32 to i64
    %count = arith.extui %n32 : i32 to i64
    %scalar = arith.cmpi ule, %type, %c3 : i64
    cf.cond_br %scalar, ^args, ^fail(%eopnotsupp : i64)
  ^args:
    %is64 = arith.cmpi eq, %type, %c2 : i64
    %cap = arith.select %is64, %c64, %c128 : i64
    %given = arith.subi %argc, %c3 : i64
    %one = arith.cmpi eq, %given, %c1 : i64
    %each = arith.cmpi eq, %given, %count : i64
    %shape = arith.ori %one, %each : i1
    %fits = arith.cmpi ule, %count, %cap : i64
    %ok = arith.andi %shape, %fits : i1
    cf.cond_br %ok, ^fill, ^usage
  ^fill:
    %vbuf = llvm.alloca %c1 x !llvm.array<64 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c512 = arith.constant 512 : i64
    %z8 = arith.constant 0 : i8
    "llvm.intr.memset"(%vbuf, %z8, %c512) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %vo = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %perr = scf.for %k = %c0 to %count step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ai0 = arith.addi %k, %c3 : i64
      %ai = arith.select %one, %c3, %ai0 : i64
      %pe_v, %pe = func.call @sh_arg_i64(%ctx, %ai) : (!llvm.ptr, i64) -> (i64, i64)
      llvm.store %pe_v, %vo : i64, !llvm.ptr
      %v = llvm.load %vo : !llvm.ptr -> i64
      scf.if %is64 {
        %qp = llvm.getelementptr %vbuf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %qp : i64, !llvm.ptr
      } else {
        %wp = llvm.getelementptr %vbuf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %w = arith.trunci %v : i64 to i32
        llvm.store %w, %wp : i32, !llvm.ptr
      }
      %first = arith.cmpi eq, %acc, %c0 : i64
      %x = arith.select %first, %pe, %acc : i64
      scf.yield %x : i64
    }
    %pbad = arith.cmpi ne, %perr, %c0 : i64
    cf.cond_br %pbad, ^usage, ^write
  ^write:
    %we = llvm.call @snd_ctl_write(%id, %vbuf) : (i64, !llvm.ptr) -> i64
    %wbad = arith.cmpi ne, %we, %c0 : i64
    cf.cond_br %wbad, ^fail(%we : i64), ^show
  ^show:
    %le = func.call @snd_ctl_line(%ctx, %id) : (!llvm.ptr, i64) -> i64
    %lbad = arith.cmpi ne, %le, %c0 : i64
    %st = arith.select %lbad, %c1, %c0 : i64
    return %st : i64
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_snd : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^fail(%fe: i64):
    %rf = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  }

  // snd ctl <id> tlv: "ctl <id> tlv: 0x<word>..." (TLV_READ, at most 256
  // bytes).
  func.func private @snd_ctl_tlv_show(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c256 = arith.constant 256 : i64
    %tlv_read = arith.constant 772 : i64
    %what = llvm.mlir.addressof @e_snd_ctl : !llvm.ptr
    %ido = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ie_v, %ie = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %ie_z = arith.constant 0 : i64
    %ie_ok = arith.cmpi eq, %ie, %ie_z : i64
    %ie_old = llvm.load %ido : !llvm.ptr -> i64
    %ie_s = arith.select %ie_ok, %ie_v, %ie_old : i64
    llvm.store %ie_s, %ido : i64, !llvm.ptr
    %id = llvm.load %ido : !llvm.ptr -> i64
    %iok = arith.cmpi eq, %ie, %c0 : i64
    cf.cond_br %iok, ^read, ^usage
  ^read:
    %buf = llvm.alloca %c1 x !llvm.array<32 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @snd_ctl_tlv(%tlv_read, %id, %buf, %c256) : (i64, i64, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %bad, ^fail(%n : i64), ^show
  ^show:
    %p0 = llvm.mlir.addressof @s_ctl : !llvm.ptr
    func.call @str(%ctx, %p0) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %id) : (!llvm.ptr, i64) -> ()
    %pt = llvm.mlir.addressof @s_ctl_tlv : !llvm.ptr
    func.call @str(%ctx, %pt) : (!llvm.ptr, !llvm.ptr) -> ()
    %words = arith.divui %n, %c4 : i64
    %sp = arith.constant 32 : i8
    scf.for %k = %c0 to %words step %c1 : i64 {
      %wp = llvm.getelementptr %buf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %w = llvm.load %wp : !llvm.ptr -> i32
      %wv = arith.extui %w : i32 to i64
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      func.call @hex(%ctx, %wv) : (!llvm.ptr, i64) -> ()
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_snd : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^fail(%fe: i64):
    %rf = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  }

  // snd ctl: the control element lines; ENODEV without a sound device.
  func.func private @snd_ctl_show(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^list, ^nodev
  ^nodev:
    %what = llvm.mlir.addressof @e_snd_ctl : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %what, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^list:
    %e = func.call @snd_ctl_list(%ctx) : (!llvm.ptr) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %st = arith.select %bad, %c1, %c0 : i64
    return %st : i64
  }

  // snd rec <seconds>: S16 stereo, 48 kHz, into a new committed object.
  func.func private @snd_rec(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c44 = arith.constant 44 : i64
    %rate = arith.constant 48000 : i64
    %c1e9 = arith.constant 1000000000 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %what = llvm.mlir.addressof @e_snd_rec : !llvm.ptr
    %s:2 = func.call @arg_opt(%ctx, %c2, %c0, %c1, %c10) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    cf.cond_br %s#1, ^store, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_snd : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^store:
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    %avail = llvm.call @snd_available() : () -> i1
    %true = arith.constant true
    %noav = arith.xori %avail, %true : i1
    %nodev = arith.ori %nost, %noav : i1
    cf.cond_br %nodev, ^fail(%enodev : i64), ^alloc
  ^alloc:
    %frames = arith.muli %s#0, %rate : i64
    %samples = arith.muli %frames, %c2 : i64
    %pcm_bytes = arith.muli %samples, %c2 : i64
    %pcm = llvm.call @alloc(%pcm_bytes) : (i64) -> !llvm.ptr
    %nopcm = llvm.icmp "eq" %pcm, %null : !llvm.ptr
    cf.cond_br %nopcm, ^fail(%enomem : i64), ^open
  ^open:
    %o = llvm.call @snd_capture_open(%rate, %c2, %c5) : (i64, i64, i64) -> i64
    %oerr = arith.cmpi ne, %o, %c0 : i64
    cf.cond_br %oerr, ^fail_pcm(%o : i64), ^capture
  ^capture:
    // (frames captured, error)
    %got:2 = scf.while (%n = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
      %short = arith.cmpi ult, %n, %frames : i64
      %clean = arith.cmpi eq, %e, %c0 : i64
      %more = arith.andi %short, %clean : i1
      scf.condition(%more) %n, %e : i64, i64
    } do {
    ^bb0(%n2: i64, %e2: i64):
      %off = arith.muli %n2, %c4 : i64
      %dst = llvm.getelementptr %pcm[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %want = arith.subi %frames, %n2 : i64
      %r = llvm.call @snd_capture_read(%dst, %want, %c1e9) : (!llvm.ptr, i64, i64) -> i64
      %fail = arith.cmpi sle, %r, %c0 : i64
      %step = arith.select %fail, %c0, %r : i64
      %n3 = arith.addi %n2, %step : i64
      // A read returns frames (> 0) or an error; 0 would not advance.
      %eio = arith.constant -5 : i64
      %zero = arith.cmpi eq, %r, %c0 : i64
      %rerr = arith.select %zero, %eio, %r : i64
      %e3 = arith.select %fail, %rerr, %c0 : i64
      scf.yield %n3, %e3 : i64, i64
    }
    %cl = llvm.call @snd_capture_close() : () -> i64
    %cerr = arith.cmpi ne, %got#1, %c0 : i64
    cf.cond_br %cerr, ^fail_pcm(%got#1 : i64), ^encode
  ^encode:
    %wcap = arith.addi %pcm_bytes, %c44 : i64
    %wav = llvm.call @alloc(%wcap) : (i64) -> !llvm.ptr
    %nowav = llvm.icmp "eq" %wav, %null : !llvm.ptr
    cf.cond_br %nowav, ^fail_pcm(%enomem : i64), ^wav
  ^wav:
    %len = llvm.call @wav_encode_s16(%wav, %wcap, %c2, %rate, %c16, %pcm, %samples) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%pcm) : (!llvm.ptr) -> ()
    %wbad = arith.cmpi slt, %len, %c0 : i64
    cf.cond_br %wbad, ^fail_wav(%einval : i64), ^create
  ^create:
    %nsh = llvm.call @store_shards(%st) : (!llvm.ptr) -> i64
    %t = llvm.call @monotonic_ns() : () -> i64
    %shard = arith.remui %t, %nsh : i64
    %id = llvm.call @obj_create(%st, %shard, %wav, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%wav) : (!llvm.ptr) -> ()
    %idbad = arith.cmpi slt, %id, %c0 : i64
    cf.cond_br %idbad, ^fail(%id : i64), ^commit
  ^commit:
    %cm = llvm.call @store_commit(%st, %shard) : (!llvm.ptr, i64) -> i64
    %cmbad = arith.cmpi slt, %cm, %c0 : i64
    cf.cond_br %cmbad, ^fail(%cm : i64), ^done
  ^done:
    %p56 = llvm.mlir.addressof @s_recorded : !llvm.ptr
    func.call @str(%ctx, %p56) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %frames) : (!llvm.ptr, i64) -> ()
    %p57 = llvm.mlir.addressof @s_rec_format : !llvm.ptr
    func.call @str(%ctx, %p57) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %id) : (!llvm.ptr, i64) -> ()
    %p58 = llvm.mlir.addressof @s_comma : !llvm.ptr
    func.call @str(%ctx, %p58) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %len) : (!llvm.ptr, i64) -> ()
    %p59 = llvm.mlir.addressof @s_bytes : !llvm.ptr
    func.call @str(%ctx, %p59) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^fail_wav(%we: i64):
    llvm.call @free(%wav) : (!llvm.ptr) -> ()
    cf.br ^fail(%we : i64)
  ^fail_pcm(%pe: i64):
    llvm.call @free(%pcm) : (!llvm.ptr) -> ()
    cf.br ^fail(%pe : i64)
  ^fail(%fe: i64):
    %rf = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  }

  func.func @sh_cmd_snd(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %bare = arith.cmpi eq, %argc, %c1 : i64
    cf.cond_br %bare, ^show, ^sub
  ^show:
    %rs = func.call @snd_show(%ctx) : (!llvm.ptr) -> i64
    return %rs : i64
  ^sub:
    %w_rec = llvm.mlir.addressof @w_rec : !llvm.ptr
    %three = arith.cmpi eq, %argc, %c3 : i64
    %rec = llvm.call @sh_arg_is(%ctx, %c1, %w_rec) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ok = arith.andi %three, %rec : i1
    cf.cond_br %ok, ^rec, ^ctl
  ^rec:
    %rr = func.call @snd_rec(%ctx) : (!llvm.ptr) -> i64
    return %rr : i64
  ^ctl:
    %w_ctl = llvm.mlir.addressof @w_ctl : !llvm.ptr
    %isctl = llvm.call @sh_arg_is(%ctx, %c1, %w_ctl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    cf.cond_br %isctl, ^ctlsub, ^usage
  ^ctlsub:
    %c2 = arith.constant 2 : i64
    %two = arith.cmpi eq, %argc, %c2 : i64
    cf.cond_br %two, ^ctllist, ^ctlarg
  ^ctllist:
    %rl = func.call @snd_ctl_show(%ctx) : (!llvm.ptr) -> i64
    return %rl : i64
  ^ctlarg:
    %c4 = arith.constant 4 : i64
    %w_tlv = llvm.mlir.addressof @w_tlv : !llvm.ptr
    %istlv = llvm.call @sh_arg_is(%ctx, %c3, %w_tlv) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %four = arith.cmpi eq, %argc, %c4 : i64
    %tlv = arith.andi %istlv, %four : i1
    cf.cond_br %tlv, ^ctltlv, ^ctlset
  ^ctltlv:
    %rt = func.call @snd_ctl_tlv_show(%ctx) : (!llvm.ptr) -> i64
    return %rt : i64
  ^ctlset:
    %ge3 = arith.cmpi uge, %argc, %c4 : i64
    cf.cond_br %ge3, ^set, ^usage
  ^set:
    %rs2 = func.call @snd_ctl_set(%ctx) : (!llvm.ptr) -> i64
    return %rs2 : i64
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_snd : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  }

  //===-- input -------------------------------------------------------------===//

  func.func private @input_show(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %enodev = arith.constant -19 : i64
    %n = llvm.call @input_devices() : () -> i64
    %none = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %none, ^nodev, ^list
  ^nodev:
    %f60 = llvm.mlir.addressof @e_input : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %f60, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^list:
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %rg = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %rmax = llvm.getelementptr %rg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ax_x = llvm.mlir.addressof @ax_x : !llvm.ptr
    %ax_y = llvm.mlir.addressof @ax_y : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p61 = llvm.mlir.addressof @s_input : !llvm.ptr
      func.call @str(%ctx, %p61) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %i) : (!llvm.ptr, i64) -> ()
      %p62 = llvm.mlir.addressof @s_colon : !llvm.ptr
      func.call @str(%ctx, %p62) : (!llvm.ptr, !llvm.ptr) -> ()
      %nl = llvm.call @input_dev_name(%i, %buf, %c64) : (i64, !llvm.ptr, i64) -> i64
      func.call @bytes(%ctx, %buf, %nl, %c64) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %sl = llvm.call @input_dev_serial(%i, %buf, %c64) : (i64, !llvm.ptr, i64) -> i64
      %hasser = arith.cmpi sgt, %sl, %c0 : i64
      scf.if %hasser {
        %p63 = llvm.mlir.addressof @s_serial : !llvm.ptr
        func.call @str(%ctx, %p63) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @bytes(%ctx, %buf, %sl, %c64) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      }
      %kind = llvm.call @input_dev_kind(%i) : (i64) -> i64
      %kb0 = arith.andi %kind, %c1 : i64
      %kb = arith.cmpi ne, %kb0, %c0 : i64
      %ptr0 = arith.andi %kind, %c2 : i64
      %ptr = arith.cmpi ne, %ptr0, %c0 : i64
      %led0 = arith.andi %kind, %c4 : i64
      %led = arith.cmpi ne, %led0, %c0 : i64
      %p64 = llvm.mlir.addressof @s_comma1 : !llvm.ptr
      func.call @str(%ctx, %p64) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.if %kb {
        %p65 = llvm.mlir.addressof @s_keyboard : !llvm.ptr
        func.call @str(%ctx, %p65) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.if %led {
        %p66 = llvm.mlir.addressof @s_leds : !llvm.ptr
        func.call @str(%ctx, %p66) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.if %ptr {
        %p67 = llvm.mlir.addressof @s_pointer : !llvm.ptr
        func.call @str(%ctx, %p67) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.for %a = %c0 to %c2 step %c1 : i64 {
          %e = llvm.call @input_abs_range(%i, %a, %rg) : (i64, i64, !llvm.ptr) -> i64
          %ok = arith.cmpi eq, %e, %c0 : i64
          scf.if %ok {
            %isx = arith.cmpi eq, %a, %c0 : i64
            %label = llvm.select %isx, %ax_x, %ax_y : i1, !llvm.ptr
            func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
            %lo = llvm.load %rg : !llvm.ptr -> i64
            %hi = llvm.load %rmax : !llvm.ptr -> i64
            func.call @inum(%ctx, %lo) : (!llvm.ptr, i64) -> ()
            %p68 = llvm.mlir.addressof @s_dotdot : !llvm.ptr
            func.call @str(%ctx, %p68) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @inum(%ctx, %hi) : (!llvm.ptr, i64) -> ()
          }
        }
      }
      %rel0 = arith.andi %kind, %c8 : i64
      %rel = arith.cmpi ne, %rel0, %c0 : i64
      scf.if %rel {
        %pm = llvm.mlir.addressof @s_mouse : !llvm.ptr
        func.call @str(%ctx, %pm) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      // ids bustype:vendor:product:version, four hex digits each.
      %ids = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %ie = llvm.call @input_dev_ids(%i, %ids) : (i64, !llvm.ptr) -> i64
      %pi = llvm.mlir.addressof @s_ids : !llvm.ptr
      func.call @str(%ctx, %pi) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.for %k = %c0 to %c4 step %c1 : i64 {
        %pk = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %v16 = llvm.load %pk : !llvm.ptr -> i16
        %v = arith.extui %v16 : i16 to i64
        %first = arith.cmpi eq, %k, %c0 : i64
        scf.if %first {
        } else {
          %colon = arith.constant 58 : i8
          func.call @chr(%ctx, %colon) : (!llvm.ptr, i8) -> ()
        }
        %hexpad2 = llvm.call @sh_puthexpad(%ctx, %v, %c4) : (!llvm.ptr, i64, i64) -> i64
      }
      %props = llvm.call @input_dev_props(%i) : (i64) -> i64
      %pp = llvm.mlir.addressof @s_props : !llvm.ptr
      func.call @str(%ctx, %pp) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @hex(%ctx, %props) : (!llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  // input pointer: "input <i>: x X y Y rel RX RY wheel W hwheel H buttons
  // 0xB packets P" for every pointer device.
  func.func private @input_pointers(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %n = llvm.call @input_devices() : () -> i64
    %st = llvm.alloca %c1 x !llvm.array<8 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %shown = scf.for %i = %c0 to %n step %c1 iter_args(%cnt = %c0) -> (i64) : i64 {
      %e = llvm.call @input_pointer(%i, %st) : (i64, !llvm.ptr) -> i64
      %isptr = arith.cmpi eq, %e, %c0 : i64
      scf.if %isptr {
        %p0 = llvm.mlir.addressof @s_input : !llvm.ptr
        func.call @str(%ctx, %p0) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %i) : (!llvm.ptr, i64) -> ()
        %x = layout.load %st, @vin_ptr::@x : !llvm.ptr -> i64
        %y = layout.load %st, @vin_ptr::@y : !llvm.ptr -> i64
        %rx = layout.load %st, @vin_ptr::@rx : !llvm.ptr -> i64
        %ry = layout.load %st, @vin_ptr::@ry : !llvm.ptr -> i64
        %wh = layout.load %st, @vin_ptr::@wheel : !llvm.ptr -> i64
        %hw = layout.load %st, @vin_ptr::@hwheel : !llvm.ptr -> i64
        %bt = layout.load %st, @vin_ptr::@buttons : !llvm.ptr -> i64
        %pk = layout.load %st, @vin_ptr::@packets : !llvm.ptr -> i64
        %p1 = llvm.mlir.addressof @s_px : !llvm.ptr
        func.call @str(%ctx, %p1) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @inum(%ctx, %x) : (!llvm.ptr, i64) -> ()
        %p2 = llvm.mlir.addressof @s_py : !llvm.ptr
        func.call @str(%ctx, %p2) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @inum(%ctx, %y) : (!llvm.ptr, i64) -> ()
        %p7 = llvm.mlir.addressof @s_prel : !llvm.ptr
        func.call @str(%ctx, %p7) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @inum(%ctx, %rx) : (!llvm.ptr, i64) -> ()
        %sp7 = arith.constant 32 : i8
        func.call @chr(%ctx, %sp7) : (!llvm.ptr, i8) -> ()
        func.call @inum(%ctx, %ry) : (!llvm.ptr, i64) -> ()
        %p3 = llvm.mlir.addressof @s_pwheel : !llvm.ptr
        func.call @str(%ctx, %p3) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @inum(%ctx, %wh) : (!llvm.ptr, i64) -> ()
        %p4 = llvm.mlir.addressof @s_phwheel : !llvm.ptr
        func.call @str(%ctx, %p4) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @inum(%ctx, %hw) : (!llvm.ptr, i64) -> ()
        %p5 = llvm.mlir.addressof @s_pbuttons : !llvm.ptr
        func.call @str(%ctx, %p5) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @hex(%ctx, %bt) : (!llvm.ptr, i64) -> ()
        %p6 = llvm.mlir.addressof @s_ppackets : !llvm.ptr
        func.call @str(%ctx, %p6) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %pk) : (!llvm.ptr, i64) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      %inc = arith.extui %isptr : i1 to i64
      %c2 = arith.addi %cnt, %inc : i64
      scf.yield %c2 : i64
    }
    %none = arith.cmpi eq, %shown, %c0 : i64
    cf.cond_br %none, ^nodev, ^done
  ^nodev:
    %f = llvm.mlir.addressof @e_input : !llvm.ptr
    %rf = llvm.call @sh_fail(%ctx, %f, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  ^done:
    return %c0 : i64
  }

  // "input <dev>: " and one UI event.
  func.func private @ui_print(%ctx: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %sp = arith.constant 32 : i8
    %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %d8 = layout.load %ev, @ui_event::@device : !llvm.ptr -> i8
    %m16 = layout.load %ev, @ui_event::@mods : !llvm.ptr -> i16
    %c32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %x32 = layout.load %ev, @ui_event::@x : !llvm.ptr -> i32
    %y32 = layout.load %ev, @ui_event::@y : !llvm.ptr -> i32
    %dx32 = layout.load %ev, @ui_event::@dx : !llvm.ptr -> i32
    %dy32 = layout.load %ev, @ui_event::@dy : !llvm.ptr -> i32
    %type = arith.extui %t8 : i8 to i64
    %dev = arith.extui %d8 : i8 to i64
    %mods = arith.extui %m16 : i16 to i64
    %code = arith.extui %c32 : i32 to i64
    %value = arith.extui %v32 : i32 to i64
    %x = arith.extsi %x32 : i32 to i64
    %y = arith.extsi %y32 : i32 to i64
    %dx = arith.extsi %dx32 : i32 to i64
    %dy = arith.extsi %dy32 : i32 to i64
    %pin = llvm.mlir.addressof @s_input : !llvm.ptr
    func.call @str(%ctx, %pin) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %dev) : (!llvm.ptr, i64) -> ()
    %pcol = llvm.mlir.addressof @s_colon : !llvm.ptr
    func.call @str(%ctx, %pcol) : (!llvm.ptr, !llvm.ptr) -> ()
    %down = llvm.mlir.addressof @ue_down : !llvm.ptr
    %up = llvm.mlir.addressof @ue_up : !llvm.ptr
    %rep = llvm.mlir.addressof @ue_repeat : !llvm.ptr
    %isdown = arith.cmpi eq, %value, %c1 : i64
    %isrep = arith.cmpi eq, %value, %c2 : i64
    %w1 = llvm.select %isdown, %down, %up : i1, !llvm.ptr
    %word = llvm.select %isrep, %rep, %w1 : i1, !llvm.ptr
    %at = llvm.mlir.addressof @ue_at : !llvm.ptr
    %ti = arith.index_cast %type : i64 to index
    scf.index_switch %ti
    case 1 {
      %p = llvm.mlir.addressof @ue_key : !llvm.ptr
      func.call @str(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %code) : (!llvm.ptr, i64) -> ()
      func.call @str(%ctx, %word) : (!llvm.ptr, !llvm.ptr) -> ()
      %pm = llvm.mlir.addressof @ue_mods : !llvm.ptr
      func.call @str(%ctx, %pm) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @hex(%ctx, %mods) : (!llvm.ptr, i64) -> ()
      scf.yield
    }
    case 2 {
      %p = llvm.mlir.addressof @ue_text : !llvm.ptr
      func.call @str(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      %tp = layout.addr %ev, @ui_event::@text[%c0] : !llvm.ptr
      func.call @bytes(%ctx, %tp, %code, %c4) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      scf.yield
    }
    case 3 {
      %p = llvm.mlir.addressof @ue_motion : !llvm.ptr
      func.call @str(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @inum(%ctx, %x) : (!llvm.ptr, i64) -> ()
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      func.call @inum(%ctx, %y) : (!llvm.ptr, i64) -> ()
      %pb = llvm.mlir.addressof @ue_by : !llvm.ptr
      func.call @str(%ctx, %pb) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @inum(%ctx, %dx) : (!llvm.ptr, i64) -> ()
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      func.call @inum(%ctx, %dy) : (!llvm.ptr, i64) -> ()
      scf.yield
    }
    case 4 {
      %p = llvm.mlir.addressof @ue_button : !llvm.ptr
      func.call @str(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %code) : (!llvm.ptr, i64) -> ()
      func.call @str(%ctx, %w1) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @str(%ctx, %at) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @inum(%ctx, %x) : (!llvm.ptr, i64) -> ()
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      func.call @inum(%ctx, %y) : (!llvm.ptr, i64) -> ()
      %pc = llvm.mlir.addressof @ue_clicks : !llvm.ptr
      func.call @str(%ctx, %pc) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %dx) : (!llvm.ptr, i64) -> ()
      // A release ends a gesture: the pointer's path since the press
      // (io/ui.mlir gesture history, whatever the queue coalesced).
      %released = arith.cmpi eq, %value, %c0 : i64
      scf.if %released {
        %c6 = arith.constant 6 : i64
        %g = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
        %n = llvm.call @ui_gesture(%g) : (!llvm.ptr) -> i64
        %some = arith.cmpi ne, %n, %c0 : i64
        scf.if %some {
          %g1 = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %g2 = llvm.getelementptr %g[2] : (!llvm.ptr) -> !llvm.ptr, i64
          %g3 = llvm.getelementptr %g[3] : (!llvm.ptr) -> !llvm.ptr, i64
          %g4 = llvm.getelementptr %g[4] : (!llvm.ptr) -> !llvm.ptr, i64
          %gdx = llvm.load %g : !llvm.ptr -> i64
          %gdy = llvm.load %g1 : !llvm.ptr -> i64
          %gdur = llvm.load %g2 : !llvm.ptr -> i64
          %gvx = llvm.load %g3 : !llvm.ptr -> i64
          %gvy = llvm.load %g4 : !llvm.ptr -> i64
          %mil = arith.constant 1000000 : i64
          %ms = arith.divui %gdur, %mil : i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          %pin2 = llvm.mlir.addressof @s_input : !llvm.ptr
          func.call @str(%ctx, %pin2) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %dev) : (!llvm.ptr, i64) -> ()
          %pcol2 = llvm.mlir.addressof @s_colon : !llvm.ptr
          func.call @str(%ctx, %pcol2) : (!llvm.ptr, !llvm.ptr) -> ()
          %pg = llvm.mlir.addressof @ue_gesture : !llvm.ptr
          func.call @str(%ctx, %pg) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @inum(%ctx, %gdx) : (!llvm.ptr, i64) -> ()
          func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
          func.call @inum(%ctx, %gdy) : (!llvm.ptr, i64) -> ()
          %pi = llvm.mlir.addressof @ue_in : !llvm.ptr
          func.call @str(%ctx, %pi) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %ms) : (!llvm.ptr, i64) -> ()
          %pms = llvm.mlir.addressof @ue_ms : !llvm.ptr
          func.call @str(%ctx, %pms) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @inum(%ctx, %gvx) : (!llvm.ptr, i64) -> ()
          func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
          func.call @inum(%ctx, %gvy) : (!llvm.ptr, i64) -> ()
          %ppx = llvm.mlir.addressof @ue_pxs : !llvm.ptr
          func.call @str(%ctx, %ppx) : (!llvm.ptr, !llvm.ptr) -> ()
          // The path's length: the coalesced motion events only show its
          // ends, the history every step (city-block pixels).
          %ssz = layout.size @ui_sample
          %hn = layout.constant @UI_GESTURE_SAMPLES
          %hb = arith.muli %ssz, %hn : i64
          %hist = llvm.alloca %hb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          %k = llvm.call @ui_gesture_history(%hist, %n) : (!llvm.ptr, i64) -> i64
          %c1p = arith.constant 1 : i64
          %path = scf.for %q = %c1p to %k step %c1p iter_args(%acc = %c0) -> (i64) : i64 {
            %qa = arith.subi %q, %c1p : i64
            %oa = arith.muli %qa, %ssz : i64
            %ob = arith.muli %q, %ssz : i64
            %sa = llvm.getelementptr %hist[%oa] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %sb = llvm.getelementptr %hist[%ob] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %xa = layout.load %sa, @ui_sample::@x : !llvm.ptr -> i32
            %ya = layout.load %sa, @ui_sample::@y : !llvm.ptr -> i32
            %xb = layout.load %sb, @ui_sample::@x : !llvm.ptr -> i32
            %yb = layout.load %sb, @ui_sample::@y : !llvm.ptr -> i32
            %dxs = arith.subi %xb, %xa : i32
            %dys = arith.subi %yb, %ya : i32
            %adx = math.absi %dxs : i32
            %ady = math.absi %dys : i32
            %ad64 = arith.extsi %adx : i32 to i64
            %ae64 = arith.extsi %ady : i32 to i64
            %st = arith.addi %ad64, %ae64 : i64
            %acc1 = arith.addi %acc, %st : i64
            scf.yield %acc1 : i64
          }
          func.call @num(%ctx, %path) : (!llvm.ptr, i64) -> ()
          %pxe = llvm.mlir.addressof @ue_px : !llvm.ptr
          func.call @str(%ctx, %pxe) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      }
      scf.yield
    }
    case 5 {
      %p = llvm.mlir.addressof @ue_wheel : !llvm.ptr
      func.call @str(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @inum(%ctx, %dy) : (!llvm.ptr, i64) -> ()
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      func.call @inum(%ctx, %dx) : (!llvm.ptr, i64) -> ()
      scf.yield
    }
    default {
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  // input watch|keys [count] [seconds]: UI events with the input focus
  // (text input on for watch, off for keys) until count or a quiet period
  // of `seconds`.
  func.func private @input_watch(%ctx: !llvm.ptr, %text: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c3600 = arith.constant 3600 : i64
    %c1000 = arith.constant 1000 : i64
    %billion = arith.constant 1000000000 : i64
    %etimedout = arith.constant -110 : i64
    %n:2 = func.call @arg_opt(%ctx, %c2, %c16, %c0, %c1000) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    %s:2 = func.call @arg_opt(%ctx, %c3, %c10, %c0, %c3600) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    %ok = arith.andi %n#1, %s#1 : i1
    cf.cond_br %ok, ^open, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_input : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^open:
    %ndev = llvm.call @input_devices() : () -> i64
    %nodev = arith.cmpi eq, %ndev, %c0 : i64
    %enodev = arith.constant -19 : i64
    cf.cond_br %nodev, ^fail(%enodev : i64), ^target
  ^target:
    %id = llvm.call @ui_target_open() : () -> i64
    %opened = arith.cmpi sge, %id, %c0 : i64
    cf.cond_br %opened, ^watch, ^fail(%id : i64)
  ^watch:
    %on = arith.extui %text : i1 to i64
    %ti = llvm.call @ui_text_input(%id, %on) : (i64, i64) -> i64
    %prev = llvm.call @ui_focus(%id) : (i64) -> i64
    %ns = arith.muli %s#0, %billion : i64
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // (events printed, error)
    %r:2 = scf.while (%k = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
      %left = arith.cmpi ult, %k, %n#0 : i64
      %clean = arith.cmpi eq, %e, %c0 : i64
      %more = arith.andi %left, %clean : i1
      scf.condition(%more) %k, %e : i64, i64
    } do {
    ^bb0(%k2: i64, %e2: i64):
      %got = llvm.call @ui_event_next(%id, %ev, %ns) : (i64, !llvm.ptr, i64) -> i64
      %have = arith.cmpi eq, %got, %c0 : i64
      scf.if %have {
        func.call @ui_print(%ctx, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %k3n = arith.addi %k2, %c1 : i64
      %knext = arith.select %have, %k3n, %k2 : i64
      // A quiet period ends the watch without an error.
      %quiet = arith.cmpi eq, %got, %etimedout : i64
      %stop = arith.select %quiet, %c1, %got : i64
      scf.yield %knext, %stop : i64, i64
    }
    // The focus goes back unless it moved on meanwhile; closing a focused
    // target returns the focus to the console.
    %back = llvm.call @ui_focus(%prev) : (i64) -> i64
    %cl = llvm.call @ui_target_close(%id) : (i64) -> i64
    %quiet_end = arith.cmpi eq, %r#1, %c1 : i64
    %clean_end = arith.cmpi eq, %r#1, %c0 : i64
    %good = arith.ori %quiet_end, %clean_end : i1
    cf.cond_br %good, ^count, ^fail(%r#1 : i64)
  ^count:
    %p71 = llvm.mlir.addressof @s_events : !llvm.ptr
    func.call @str(%ctx, %p71) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %r#0) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^fail(%err: i64):
    %f72 = llvm.mlir.addressof @e_input_watch : !llvm.ptr
    %rf = llvm.call @sh_fail(%ctx, %f72, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  }

  // input state: every device's evdev state, then the pointer.
  func.func private @input_state(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %enodev = arith.constant -19 : i64
    %sp = arith.constant 32 : i8
    %kcnt = layout.constant @KEY_CNT
    %evrel = layout.constant @EV_REL
    %evabs = layout.constant @EV_ABS
    %rwheel = layout.constant @REL_WHEEL
    %rhwheel = layout.constant @REL_HWHEEL
    %n = llvm.call @input_devices() : () -> i64
    %none = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %none, ^nodev, ^list
  ^nodev:
    %f60 = llvm.mlir.addressof @e_input : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %f60, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^list:
    %stats = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %v = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ax_y = llvm.mlir.addressof @ax_y : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p61 = llvm.mlir.addressof @s_input : !llvm.ptr
      func.call @str(%ctx, %p61) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %i) : (!llvm.ptr, i64) -> ()
      %p62 = llvm.mlir.addressof @s_colon : !llvm.ptr
      func.call @str(%ctx, %p62) : (!llvm.ptr, !llvm.ptr) -> ()
      %sr = llvm.call @input_dev_stats(%i, %stats) : (i64, !llvm.ptr) -> i64
      %frames = llvm.load %stats : !llvm.ptr -> i64
      %lp = llvm.getelementptr %stats[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %lost = llvm.load %lp : !llvm.ptr -> i64
      %ep = llvm.getelementptr %stats[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %err = llvm.load %ep : !llvm.ptr -> i64
      %pf = llvm.mlir.addressof @st_frames : !llvm.ptr
      func.call @str(%ctx, %pf) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %frames) : (!llvm.ptr, i64) -> ()
      %pl = llvm.mlir.addressof @st_lost : !llvm.ptr
      func.call @str(%ctx, %pl) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %lost) : (!llvm.ptr, i64) -> ()
      %pk = llvm.mlir.addressof @st_keys : !llvm.ptr
      func.call @str(%ctx, %pk) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.for %code = %c0 to %kcnt step %c1 : i64 {
        %held = llvm.call @input_key_down(%i, %code) : (i64, i64) -> i64
        %is = arith.cmpi eq, %held, %c1 : i64
        scf.if %is {
          func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
          func.call @num(%ctx, %code) : (!llvm.ptr, i64) -> ()
        }
      }
      %kind = llvm.call @input_dev_kind(%i) : (i64) -> i64
      %ab = arith.andi %kind, %c2 : i64
      %hasabs = arith.cmpi ne, %ab, %c0 : i64
      scf.if %hasabs {
        %pa = llvm.mlir.addressof @st_abs : !llvm.ptr
        func.call @str(%ctx, %pa) : (!llvm.ptr, !llvm.ptr) -> ()
        %e0 = llvm.call @input_axis(%i, %evabs, %c0, %v) : (i64, i64, i64, !llvm.ptr) -> i64
        %ax = llvm.load %v : !llvm.ptr -> i64
        func.call @inum(%ctx, %ax) : (!llvm.ptr, i64) -> ()
        func.call @str(%ctx, %ax_y) : (!llvm.ptr, !llvm.ptr) -> ()
        %e1 = llvm.call @input_axis(%i, %evabs, %c1, %v) : (i64, i64, i64, !llvm.ptr) -> i64
        %ay = llvm.load %v : !llvm.ptr -> i64
        func.call @inum(%ctx, %ay) : (!llvm.ptr, i64) -> ()
      }
      %rb = arith.andi %kind, %c8 : i64
      %hasrel = arith.cmpi ne, %rb, %c0 : i64
      scf.if %hasrel {
        %pr = llvm.mlir.addressof @st_rel : !llvm.ptr
        func.call @str(%ctx, %pr) : (!llvm.ptr, !llvm.ptr) -> ()
        %e0 = llvm.call @input_axis(%i, %evrel, %c0, %v) : (i64, i64, i64, !llvm.ptr) -> i64
        %rx = llvm.load %v : !llvm.ptr -> i64
        func.call @inum(%ctx, %rx) : (!llvm.ptr, i64) -> ()
        func.call @str(%ctx, %ax_y) : (!llvm.ptr, !llvm.ptr) -> ()
        %e1 = llvm.call @input_axis(%i, %evrel, %c1, %v) : (i64, i64, i64, !llvm.ptr) -> i64
        %ry = llvm.load %v : !llvm.ptr -> i64
        func.call @inum(%ctx, %ry) : (!llvm.ptr, i64) -> ()
        %pw = llvm.mlir.addressof @st_wheel : !llvm.ptr
        func.call @str(%ctx, %pw) : (!llvm.ptr, !llvm.ptr) -> ()
        %e2 = llvm.call @input_axis(%i, %evrel, %rwheel, %v) : (i64, i64, i64, !llvm.ptr) -> i64
        %rw = llvm.load %v : !llvm.ptr -> i64
        func.call @inum(%ctx, %rw) : (!llvm.ptr, i64) -> ()
        %ph = llvm.mlir.addressof @st_hwheel : !llvm.ptr
        func.call @str(%ctx, %ph) : (!llvm.ptr, !llvm.ptr) -> ()
        %e3 = llvm.call @input_axis(%i, %evrel, %rhwheel, %v) : (i64, i64, i64, !llvm.ptr) -> i64
        %rh = llvm.load %v : !llvm.ptr -> i64
        func.call @inum(%ctx, %rh) : (!llvm.ptr, i64) -> ()
      }
      %haserr = arith.cmpi ne, %err, %c0 : i64
      scf.if %haserr {
        %pe = llvm.mlir.addressof @st_err : !llvm.ptr
        func.call @str(%ctx, %pe) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @inum(%ctx, %err) : (!llvm.ptr, i64) -> ()
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    %pt = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %gen = llvm.call @ui_pointer(%pt) : (!llvm.ptr) -> i64
    %px = llvm.load %pt : !llvm.ptr -> i64
    %pyp = llvm.getelementptr %pt[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %py = llvm.load %pyp : !llvm.ptr -> i64
    %pbp = llvm.getelementptr %pt[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %pb = llvm.load %pbp : !llvm.ptr -> i64
    %pp = llvm.mlir.addressof @st_pointer : !llvm.ptr
    func.call @str(%ctx, %pp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @inum(%ctx, %px) : (!llvm.ptr, i64) -> ()
    func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
    func.call @inum(%ctx, %py) : (!llvm.ptr, i64) -> ()
    %pbs = llvm.mlir.addressof @st_buttons : !llvm.ptr
    func.call @str(%ctx, %pbs) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %pb) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %mods = llvm.call @ui_mods() : () -> i64
    %pm = llvm.mlir.addressof @st_mods : !llvm.ptr
    func.call @str(%ctx, %pm) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %mods) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // input led <dev> <led> on|off.
  func.func private @input_led(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c15 = arith.constant 15 : i64
    %w_on = llvm.mlir.addressof @w_on : !llvm.ptr
    %w_off = llvm.mlir.addressof @w_off : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %five = arith.cmpi eq, %argc, %c5 : i64
    %dev:2 = func.call @arg_opt(%ctx, %c2, %c0, %c0, %c15) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    %led:2 = func.call @arg_opt(%ctx, %c3, %c0, %c0, %c15) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    %on = llvm.call @sh_arg_is(%ctx, %c4, %w_on) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %off = llvm.call @sh_arg_is(%ctx, %c4, %w_off) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %state = arith.ori %on, %off : i1
    %a0 = arith.andi %five, %dev#1 : i1
    %a1 = arith.andi %a0, %led#1 : i1
    %ok = arith.andi %a1, %state : i1
    cf.cond_br %ok, ^set, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_input : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^set:
    %v = arith.extui %on : i1 to i64
    %e = llvm.call @input_set_led(%dev#0, %led#0, %v) : (i64, i64, i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^fail, ^done
  ^fail:
    %f73 = llvm.mlir.addressof @e_input_led : !llvm.ptr
    %rf = llvm.call @sh_fail(%ctx, %f73, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  ^done:
    %p74 = llvm.mlir.addressof @s_input : !llvm.ptr
    func.call @str(%ctx, %p74) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %dev#0) : (!llvm.ptr, i64) -> ()
    %p75 = llvm.mlir.addressof @s_led : !llvm.ptr
    func.call @str(%ctx, %p75) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %led#0) : (!llvm.ptr, i64) -> ()
    %word = llvm.select %on, %w_on, %w_off : i1, !llvm.ptr
    %p76 = llvm.mlir.addressof @s_space : !llvm.ptr
    func.call @str(%ctx, %p76) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @str(%ctx, %word) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  func.func @sh_cmd_input(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %bare = arith.cmpi eq, %argc, %c1 : i64
    cf.cond_br %bare, ^show, ^sub
  ^show:
    %rs = func.call @input_show(%ctx) : (!llvm.ptr) -> i64
    return %rs : i64
  ^sub:
    %w_watch = llvm.mlir.addressof @w_watch : !llvm.ptr
    %w_keys = llvm.mlir.addressof @w_keys : !llvm.ptr
    %w_state = llvm.mlir.addressof @w_state : !llvm.ptr
    %w_led = llvm.mlir.addressof @w_led : !llvm.ptr
    %w_ptr = llvm.mlir.addressof @w_pointer : !llvm.ptr
    %watch = llvm.call @sh_arg_is(%ctx, %c1, %w_watch) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %keys = llvm.call @sh_arg_is(%ctx, %c1, %w_keys) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %state = llvm.call @sh_arg_is(%ctx, %c1, %w_state) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %led = llvm.call @sh_arg_is(%ctx, %c1, %w_led) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ptr = llvm.call @sh_arg_is(%ctx, %c1, %w_ptr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %short = arith.cmpi ule, %argc, %c4 : i64
    %wk = arith.ori %watch, %keys : i1
    %w = arith.andi %wk, %short : i1
    %two = arith.cmpi eq, %argc, %c2 : i64
    %sv = arith.andi %state, %two : i1
    %ptr2 = arith.andi %ptr, %two : i1
    cf.cond_br %w, ^watch, ^t0
  ^watch:
    %rw = func.call @input_watch(%ctx, %watch) : (!llvm.ptr, i1) -> i64
    return %rw : i64
  ^t0:
    cf.cond_br %sv, ^state, ^t1
  ^state:
    %rs2 = func.call @input_state(%ctx) : (!llvm.ptr) -> i64
    return %rs2 : i64
  ^t1:
    cf.cond_br %led, ^led, ^t2
  ^led:
    %rl = func.call @input_led(%ctx) : (!llvm.ptr) -> i64
    return %rl : i64
  ^t2:
    cf.cond_br %ptr2, ^pointer, ^usage
  ^pointer:
    %rp = func.call @input_pointers(%ctx) : (!llvm.ptr) -> i64
    return %rp : i64
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_input : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  }

  //===-- gpu ---------------------------------------------------------------===//

  // Byte i of the EDID block e.
  func.func private @eb(%e: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %e[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %p : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }

  // EDID base block (VESA E-EDID 1.4 §3): manufacturer id (three 5-bit
  // letters, big endian, at 8), product code (le16 at 10), year (byte 17 +
  // 1990), the monitor name (display descriptor tag 0xFC, text up to 0x0A)
  // and the preferred mode (first detailed timing descriptor: nonzero
  // pixel clock; active pixels in bytes 2/4 and 5/7).  Descriptors are the
  // four 18-byte blocks at 54.
  func.func private @edid_show(%ctx: !llvm.ptr, %e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c31 = arith.constant 31 : i64
    %c54 = arith.constant 54 : i64
    %c64 = arith.constant 64 : i64
    %c252 = arith.constant 252 : i64
    %c1990 = arith.constant 1990 : i64
    %b8 = func.call @eb(%e, %c8) : (!llvm.ptr, i64) -> i64
    %b9 = func.call @eb(%e, %c9) : (!llvm.ptr, i64) -> i64
    %hi = arith.shli %b8, %c8 : i64
    %vid = arith.ori %hi, %b9 : i64
    %p77 = llvm.mlir.addressof @s_edid : !llvm.ptr
    func.call @str(%ctx, %p77) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.for %k = %c0 to %c3 step %c1 : i64 {
      %two = arith.subi %c2, %k : i64
      %sh = arith.muli %two, %c5 : i64
      %l0 = arith.shrui %vid, %sh : i64
      %l1 = arith.andi %l0, %c31 : i64
      %l = arith.addi %l1, %c64 : i64
      %ch = arith.trunci %l : i64 to i8
      func.call @chr(%ctx, %ch) : (!llvm.ptr, i8) -> ()
    }
    %b10 = func.call @eb(%e, %c10) : (!llvm.ptr, i64) -> i64
    %b11 = func.call @eb(%e, %c11) : (!llvm.ptr, i64) -> i64
    %ph = arith.shli %b11, %c8 : i64
    %prod = arith.ori %ph, %b10 : i64
    %b17 = func.call @eb(%e, %c17) : (!llvm.ptr, i64) -> i64
    %year = arith.addi %b17, %c1990 : i64
    %p78 = llvm.mlir.addressof @s_product : !llvm.ptr
    func.call @str(%ctx, %p78) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %prod) : (!llvm.ptr, i64) -> ()
    %p79 = llvm.mlir.addressof @s_year : !llvm.ptr
    func.call @str(%ctx, %p79) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %year) : (!llvm.ptr, i64) -> ()
    // (preferred mode printed)
    %done = scf.for %d = %c0 to %c4 step %c1 iter_args(%shown = %c0) -> (i64) : i64 {
      %dm = arith.muli %d, %c18 : i64
      %off = arith.addi %c54, %dm : i64
      %pc0 = func.call @eb(%e, %off) : (!llvm.ptr, i64) -> i64
      %o1 = arith.addi %off, %c1 : i64
      %pc1 = func.call @eb(%e, %o1) : (!llvm.ptr, i64) -> i64
      %pclk = arith.ori %pc0, %pc1 : i64
      %timing = arith.cmpi ne, %pclk, %c0 : i64
      %first = arith.cmpi eq, %shown, %c0 : i64
      %mode = arith.andi %timing, %first : i1
      scf.if %mode {
        %o2 = arith.addi %off, %c2 : i64
        %o4 = arith.addi %off, %c4 : i64
        %o5 = arith.addi %off, %c5 : i64
        %o7 = arith.addi %off, %c7 : i64
        %hlo = func.call @eb(%e, %o2) : (!llvm.ptr, i64) -> i64
        %hhi0 = func.call @eb(%e, %o4) : (!llvm.ptr, i64) -> i64
        %vlo = func.call @eb(%e, %o5) : (!llvm.ptr, i64) -> i64
        %vhi0 = func.call @eb(%e, %o7) : (!llvm.ptr, i64) -> i64
        %hhi1 = arith.shrui %hhi0, %c4 : i64
        %vhi1 = arith.shrui %vhi0, %c4 : i64
        %hhi = arith.shli %hhi1, %c8 : i64
        %vhi = arith.shli %vhi1, %c8 : i64
        %w = arith.ori %hhi, %hlo : i64
        %h = arith.ori %vhi, %vlo : i64
        %p80 = llvm.mlir.addressof @s_preferred : !llvm.ptr
        func.call @str(%ctx, %p80) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %w) : (!llvm.ptr, i64) -> ()
        %p81 = llvm.mlir.addressof @s_x : !llvm.ptr
        func.call @str(%ctx, %p81) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %h) : (!llvm.ptr, i64) -> ()
      }
      %o3 = arith.addi %off, %c3 : i64
      %tag = func.call @eb(%e, %o3) : (!llvm.ptr, i64) -> i64
      %isname0 = arith.cmpi eq, %tag, %c252 : i64
      %notiming = arith.cmpi eq, %pclk, %c0 : i64
      %isname = arith.andi %isname0, %notiming : i1
      scf.if %isname {
        %p82 = llvm.mlir.addressof @s_name : !llvm.ptr
        func.call @str(%ctx, %p82) : (!llvm.ptr, !llvm.ptr) -> ()
        %o5n = arith.addi %off, %c5 : i64
        %np = llvm.getelementptr %e[%o5n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        // Text up to the 0x0A terminator (13 bytes at most).
        %len = scf.while (%i = %c0) : (i64) -> i64 {
          %in = arith.cmpi ult, %i, %c13 : i64
          %go = scf.if %in -> (i1) {
            %oi = arith.addi %o5n, %i : i64
            %b = func.call @eb(%e, %oi) : (!llvm.ptr, i64) -> i64
            %lf = arith.cmpi ne, %b, %c10 : i64
            scf.yield %lf : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%go) %i : i64
        } do {
        ^bb0(%j: i64):
          %j1 = arith.addi %j, %c1 : i64
          scf.yield %j1 : i64
        }
        %x = llvm.call @sh_write(%ctx, %np, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      }
      %now = arith.select %mode, %c1, %shown : i64
      scf.yield %now : i64
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  func.func @sh_cmd_gpu(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %enodev = arith.constant -19 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %bare = arith.cmpi eq, %argc, %c1 : i64
    %c2r = arith.constant 2 : i64
    %two = arith.cmpi eq, %argc, %c2r : i64
    %sr = llvm.mlir.addressof @s_gpu_reset : !llvm.ptr
    %isr = llvm.call @sh_arg_is(%ctx, %c1, %sr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %doreset = arith.andi %two, %isr : i1
    %c3a = arith.constant 3 : i64
    %three = arith.cmpi eq, %argc, %c3a : i64
    %sf = llvm.mlir.addressof @s_gpu_fill : !llvm.ptr
    %isf = llvm.call @sh_arg_is(%ctx, %c1, %sf) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %dofill = arith.andi %three, %isf : i1
    cf.cond_br %bare, ^check, ^more
  ^more:
    cf.cond_br %doreset, ^reset, ^more2
  ^more2:
    cf.cond_br %dofill, ^fill, ^usage
  ^fill:
    // `gpu fill <k>`: every GPU frame build's fill in k ranges (0:
    // adaptive; render/gpurender.mlir gpur_fill_ranges).
    %fo = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %fe_v, %fe = func.call @sh_arg_u64(%ctx, %c2r) : (!llvm.ptr, i64) -> (i64, i64)
    %fe_z = arith.constant 0 : i64
    %fe_ok = arith.cmpi eq, %fe, %fe_z : i64
    %fe_old = llvm.load %fo : !llvm.ptr -> i64
    %fe_s = arith.select %fe_ok, %fe_v, %fe_old : i64
    llvm.store %fe_s, %fo : i64, !llvm.ptr
    %fok = arith.cmpi eq, %fe, %c0 : i64
    cf.cond_br %fok, ^fill_set, ^usage
  ^fill_set:
    %fk = llvm.load %fo : !llvm.ptr -> i64
    %prev = llvm.call @gpur_fill_ranges(%fk) : (i64) -> i64
    %mf = llvm.mlir.addressof @m_gpu_fill : !llvm.ptr
    %wf = llvm.call @sh_puts(%ctx, %mf) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @num(%ctx, %fk) : (!llvm.ptr, i64) -> ()
    %mw = llvm.mlir.addressof @m_gpu_was : !llvm.ptr
    %ww = llvm.call @sh_puts(%ctx, %mw) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @num(%ctx, %prev) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^reset:
    // `gpu reset`: the device reset through the virtio core; the display
    // and the renderers are rebuilt (virtio/gpu.mlir gpu_reset).
    %rr = llvm.call @gpu_reset() : () -> i64
    %rok = arith.cmpi eq, %rr, %c0 : i64
    cf.cond_br %rok, ^reset_ok, ^reset_fail
  ^reset_ok:
    %mrs = llvm.mlir.addressof @m_gpu_reset : !llvm.ptr
    %w1 = llvm.call @sh_puts(%ctx, %mrs) : (!llvm.ptr, !llvm.ptr) -> i64
    %gn = llvm.call @gpu_generation() : () -> i64
    func.call @num(%ctx, %gn) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^reset_fail:
    %ers = llvm.mlir.addressof @e_gpu_reset : !llvm.ptr
    %fr = llvm.call @sh_fail(%ctx, %ers, %rr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %fr : i64
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_gpu : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^check:
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^show, ^nodev
  ^nodev:
    %f83 = llvm.mlir.addressof @e_gpu : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %f83, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^show:
    %feat = llvm.call @gpu_features() : () -> i64
    %nscan = llvm.call @gpu_num_scanouts() : () -> i64
    %ncaps = llvm.call @gpu_num_capsets() : () -> i64
    %gen = llvm.call @gpu_display_gen() : () -> i64
    %p84 = llvm.mlir.addressof @s_gpu_features : !llvm.ptr
    func.call @str(%ctx, %p84) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %feat) : (!llvm.ptr, i64) -> ()
    %p85 = llvm.mlir.addressof @s_scanouts : !llvm.ptr
    func.call @str(%ctx, %p85) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %nscan) : (!llvm.ptr, i64) -> ()
    %p86 = llvm.mlir.addressof @s_capsets : !llvm.ptr
    func.call @str(%ctx, %p86) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %ncaps) : (!llvm.ptr, i64) -> ()
    %p87 = llvm.mlir.addressof @s_display_changes : !llvm.ptr
    func.call @str(%ctx, %p87) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %gen) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %maxs = layout.constant @GPU_MAX_SCANOUTS
    %ns = arith.minui %nscan, %maxs : i64
    %rsz = layout.size @gpu_rect
    %rect = llvm.alloca %rsz x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
    scf.for %s = %c0 to %ns step %c1 : i64 {
      %p88 = llvm.mlir.addressof @s_display : !llvm.ptr
      func.call @str(%ctx, %p88) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %s) : (!llvm.ptr, i64) -> ()
      %p89 = llvm.mlir.addressof @s_colon : !llvm.ptr
      func.call @str(%ctx, %p89) : (!llvm.ptr, !llvm.ptr) -> ()
      %en = llvm.call @gpu_display(%s, %rect) : (i64, !llvm.ptr) -> i64
      %bad = arith.cmpi slt, %en, %c0 : i64
      %off = arith.cmpi eq, %en, %c0 : i64
      scf.if %bad {
        func.call @err(%ctx, %en) : (!llvm.ptr, i64) -> ()
      } else {
        scf.if %off {
          %p90 = llvm.mlir.addressof @s_disabled : !llvm.ptr
          func.call @str(%ctx, %p90) : (!llvm.ptr, !llvm.ptr) -> ()
        } else {
          %x32 = layout.load %rect, @gpu_rect::@x : !llvm.ptr -> i32
          %y32 = layout.load %rect, @gpu_rect::@y : !llvm.ptr -> i32
          %w32 = layout.load %rect, @gpu_rect::@width : !llvm.ptr -> i32
          %h32 = layout.load %rect, @gpu_rect::@height : !llvm.ptr -> i32
          %x = arith.extui %x32 : i32 to i64
          %y = arith.extui %y32 : i32 to i64
          %w = arith.extui %w32 : i32 to i64
          %h = arith.extui %h32 : i32 to i64
          func.call @num(%ctx, %w) : (!llvm.ptr, i64) -> ()
          %p91 = llvm.mlir.addressof @s_x : !llvm.ptr
          func.call @str(%ctx, %p91) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %h) : (!llvm.ptr, i64) -> ()
          %p92 = llvm.mlir.addressof @s_at : !llvm.ptr
          func.call @str(%ctx, %p92) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %x) : (!llvm.ptr, i64) -> ()
          %p93 = llvm.mlir.addressof @s_comma1 : !llvm.ptr
          func.call @str(%ctx, %p93) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @num(%ctx, %y) : (!llvm.ptr, i64) -> ()
        }
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    %esz = llvm.call @gpu_edid_size() : () -> i64
    %full = arith.cmpi uge, %esz, %c128 : i64
    %edid = llvm.call @gpu_edid() : () -> !llvm.ptr
    // Header 00 FF FF FF FF FF FF 00.
    %magic = arith.constant 72057594037927680 : i64
    %h0 = scf.if %full -> (i64) {
      %v = llvm.load %edid {alignment = 1 : i64} : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %valid = arith.cmpi eq, %h0, %magic : i64
    scf.if %valid {
      func.call @edid_show(%ctx, %edid) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %p94 = llvm.mlir.addressof @s_edid_none : !llvm.ptr
      func.call @str(%ctx, %p94) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  //===-- vcrypto -----------------------------------------------------------===//

  // Bytes per second of `bytes` in `ns`, as MiB/s with one decimal.
  func.func private @rate(%ctx: !llvm.ptr, %bytes: i64, %ns: i64) {
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c1e10 = arith.constant 10000000000 : i64
    %d = arith.maxui %ns, %c1 : i64
    %scaled = arith.muli %bytes, %c1e10 : i64
    %per = arith.divui %scaled, %d : i64
    %tenths = arith.shrui %per, %c20 : i64
    %x = llvm.call @sh_putfrac(%ctx, %tenths, %c10, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    return
  }

  // One algorithm of `vcrypto bench`: encrypt src (len bytes, 4 KiB
  // requests) into enc, decrypt enc into dec, compare.  aead: AES-128-GCM
  // (12-byte IV, 16-byte tag after each ciphertext chunk), else
  // AES-128-CBC (16-byte IV).  Returns 0 or the first error (-EIO for a
  // round trip mismatch); *ns = encryption time.
  func.func private @bench_one(%aead: i1, %key: !llvm.ptr, %iv: !llvm.ptr, %src: !llvm.ptr, %enc: !llvm.ptr, %dec: !llvm.ptr, %len: i64, %ns: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %chunk = arith.constant 4096 : i64
    %eio = arith.constant -5 : i64
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    // GCM 1 (service AEAD 3) / AES_CBC 3 (service CIPHER 0).
    %algo = arith.select %aead, %c1, %c3 : i64
    %service = arith.select %aead, %c3, %c0 : i64
    %ivlen = arith.select %aead, %c12, %c16 : i64
    %tag = arith.select %aead, %c16, %c0 : i64
    %stride = arith.addi %chunk, %tag : i64
    %ids = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %idd = llvm.getelementptr %ids[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %e1 = scf.if %aead -> (i64) {
      %a = llvm.call @vcrypto_aead_session(%algo, %key, %c16, %c16, %c0, %c1, %ids) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %a : i64
    } else {
      %a = llvm.call @vcrypto_cipher_session(%algo, %key, %c16, %c1, %ids) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %a : i64
    }
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    cf.cond_br %ok1, ^dec_session, ^out(%e1 : i64)
  ^dec_session:
    %e2 = scf.if %aead -> (i64) {
      %a = llvm.call @vcrypto_aead_session(%algo, %key, %c16, %c16, %c0, %c2, %idd) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %a : i64
    } else {
      %a = llvm.call @vcrypto_cipher_session(%algo, %key, %c16, %c2, %idd) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %a : i64
    }
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    cf.cond_br %ok2, ^run, ^destroy_enc(%e2 : i64)
  ^run:
    %sid = llvm.load %ids : !llvm.ptr -> i64
    %did = llvm.load %idd : !llvm.ptr -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %ee = scf.for %off = %c0 to %len step %chunk iter_args(%e = %c0) -> (i64) : i64 {
      %clean = arith.cmpi eq, %e, %c0 : i64
      %r = scf.if %clean -> (i64) {
        %k = arith.divui %off, %chunk : i64
        %eo = arith.muli %k, %stride : i64
        %s = llvm.getelementptr %src[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.getelementptr %enc[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = scf.if %aead -> (i64) {
          %dl = arith.addi %chunk, %c16 : i64
          %a = llvm.call @vcrypto_aead(%sid, %algo, %c1, %iv, %ivlen, %null, %c0, %s, %chunk, %d, %dl, %c16) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          scf.yield %a : i64
        } else {
          %a = llvm.call @vcrypto_cipher(%sid, %algo, %c1, %iv, %ivlen, %s, %d, %chunk) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %a : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %r : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    llvm.store %dt, %ns : i64, !llvm.ptr
    %de = scf.for %off = %c0 to %len step %chunk iter_args(%e = %ee) -> (i64) : i64 {
      %clean = arith.cmpi eq, %e, %c0 : i64
      %r = scf.if %clean -> (i64) {
        %k = arith.divui %off, %chunk : i64
        %eo = arith.muli %k, %stride : i64
        %s = llvm.getelementptr %enc[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.getelementptr %dec[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = scf.if %aead -> (i64) {
          %sl = arith.addi %chunk, %c16 : i64
          %a = llvm.call @vcrypto_aead(%did, %algo, %c2, %iv, %ivlen, %null, %c0, %s, %sl, %d, %chunk, %c16) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          scf.yield %a : i64
        } else {
          %a = llvm.call @vcrypto_cipher(%did, %algo, %c2, %iv, %ivlen, %s, %d, %chunk) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %a : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %r : i64
    }
    %ran = arith.cmpi eq, %de, %c0 : i64
    %cmp = scf.if %ran -> (i64) {
      %m = llvm.call @memcmp(%src, %dec, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %same = arith.cmpi eq, %m, %z32 : i32
      %v = arith.select %same, %c0, %eio : i64
      scf.yield %v : i64
    } else {
      scf.yield %de : i64
    }
    %x2 = llvm.call @vcrypto_session_destroy(%service, %did) : (i64, i64) -> i64
    cf.br ^destroy_enc(%cmp : i64)
  ^destroy_enc(%r2: i64):
    %sid2 = llvm.load %ids : !llvm.ptr -> i64
    %x1 = llvm.call @vcrypto_session_destroy(%service, %sid2) : (i64, i64) -> i64
    cf.br ^out(%r2 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func private @vcrypto_bench(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c1000 = arith.constant 1000 : i64
    %c1024 = arith.constant 1024 : i64
    %c4112 = arith.constant 4112 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kib:2 = func.call @arg_opt(%ctx, %c2, %c64, %c4, %c1024) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    // Whole 4 KiB requests.
    %r4 = arith.remui %kib#0, %c4 : i64
    %whole = arith.cmpi eq, %r4, %c0 : i64
    %ok = arith.andi %kib#1, %whole : i1
    cf.cond_br %ok, ^alloc, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_vcrypto : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^alloc:
    %len = arith.muli %kib#0, %c1024 : i64
    %chunks = arith.divui %kib#0, %c4 : i64
    %enclen = arith.muli %chunks, %c4112 : i64
    %src = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    %enc = llvm.call @alloc(%enclen) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %src, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %enc, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %dec, %null : !llvm.ptr
    %n01 = arith.ori %n0, %n1 : i1
    %nomem = arith.ori %n01, %n2 : i1
    cf.cond_br %nomem, ^nomem, ^run
  ^nomem:
    scf.if %n0 {
    } else {
      llvm.call @free(%src) : (!llvm.ptr) -> ()
    }
    scf.if %n1 {
    } else {
      llvm.call @free(%enc) : (!llvm.ptr) -> ()
    }
    scf.if %n2 {
    } else {
      llvm.call @free(%dec) : (!llvm.ptr) -> ()
    }
    %f95 = llvm.mlir.addressof @e_vcrypto_bench : !llvm.ptr
    %rn = llvm.call @sh_fail(%ctx, %f95, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rn : i64
  ^run:
    %key = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %iv = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %ns = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%src, %len) : (!llvm.ptr, i64) -> ()
    llvm.call @rng_bytes(%key, %c16) : (!llvm.ptr, i64) -> ()
    llvm.call @rng_bytes(%iv, %c16) : (!llvm.ptr, i64) -> ()
    %cipher_algos = llvm.call @vcrypto_cipher_algos() : () -> i64
    %aead_algos = llvm.call @vcrypto_aead_algos() : () -> i64
    %services = llvm.call @vcrypto_services() : () -> i64
    // CIPHER service bit 0 with AES_CBC (3); AEAD service bit 3 with GCM (1).
    %cbc0 = arith.shrui %cipher_algos, %c3 : i64
    %cbc1 = arith.andi %cbc0, %services : i64
    %cbc2 = arith.andi %cbc1, %c1 : i64
    %has_cbc = arith.cmpi ne, %cbc2, %c0 : i64
    %gcm0 = arith.shrui %aead_algos, %c1 : i64
    %svc3 = arith.shrui %services, %c3 : i64
    %gcm1 = arith.andi %gcm0, %svc3 : i64
    %gcm2 = arith.andi %gcm1, %c1 : i64
    %has_gcm = arith.cmpi ne, %gcm2, %c0 : i64
    %n_cbc = llvm.mlir.addressof @n_aes_128_cbc : !llvm.ptr
    %n_gcm = llvm.mlir.addressof @n_aes_128_gcm : !llvm.ptr
    %false = arith.constant false
    %true = arith.constant true
    %f_cbc = func.call @bench_report(%ctx, %n_cbc, %has_cbc, %false, %key, %iv, %src, %enc, %dec, %len, %ns) : (!llvm.ptr, !llvm.ptr, i1, i1, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %f_gcm = func.call @bench_report(%ctx, %n_gcm, %has_gcm, %true, %key, %iv, %src, %enc, %dec, %len, %ns) : (!llvm.ptr, !llvm.ptr, i1, i1, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    %failed = arith.ori %f_cbc, %f_gcm : i64
    %bad = arith.cmpi ne, %failed, %c0 : i64
    %st = arith.select %bad, %c1, %c0 : i64
    return %st : i64
  }

  // "<name>: <K> KiB in <us> us, <rate> MiB/s, round trip ok" or
  // "<name>: unsupported" or "<name>: <error>"; 1 after an error.
  func.func private @bench_report(%ctx: !llvm.ptr, %name: !llvm.ptr, %has: i1, %aead: i1, %key: !llvm.ptr, %iv: !llvm.ptr, %src: !llvm.ptr, %enc: !llvm.ptr, %dec: !llvm.ptr, %len: i64, %ns: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c1000 = arith.constant 1000 : i64
    func.call @str(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
    %r = scf.if %has -> (i64) {
      %e = func.call @bench_one(%aead, %key, %iv, %src, %enc, %dec, %len, %ns) : (i1, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      scf.if %bad {
        func.call @err(%ctx, %e) : (!llvm.ptr, i64) -> ()
      } else {
        %t = llvm.load %ns : !llvm.ptr -> i64
        %kib = arith.shrui %len, %c10 : i64
        %us = arith.divui %t, %c1000 : i64
        func.call @num(%ctx, %kib) : (!llvm.ptr, i64) -> ()
        %p96 = llvm.mlir.addressof @s_kib_in : !llvm.ptr
        func.call @str(%ctx, %p96) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @num(%ctx, %us) : (!llvm.ptr, i64) -> ()
        %p97 = llvm.mlir.addressof @s_us : !llvm.ptr
        func.call @str(%ctx, %p97) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @rate(%ctx, %len, %t) : (!llvm.ptr, i64, i64) -> ()
        %p98 = llvm.mlir.addressof @s_mib_s_round_trip_ok : !llvm.ptr
        func.call @str(%ctx, %p98) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %v = arith.select %bad, %c1, %c0 : i64
      scf.yield %v : i64
    } else {
      %p99 = llvm.mlir.addressof @s_unsupported : !llvm.ptr
      func.call @str(%ctx, %p99) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @sh_cmd_vcrypto(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %enodev = arith.constant -19 : i64
    %services = llvm.call @vcrypto_services() : () -> i64
    %none = arith.cmpi eq, %services, %c0 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %bare = arith.cmpi eq, %argc, %c1 : i64
    %w_bench = llvm.mlir.addressof @w_bench : !llvm.ptr
    %bench = llvm.call @sh_arg_is(%ctx, %c1, %w_bench) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %short = arith.cmpi ule, %argc, %c3 : i64
    %isbench = arith.andi %bench, %short : i1
    %w_sha256 = llvm.mlir.addressof @w_sha256 : !llvm.ptr
    %w_hmac = llvm.mlir.addressof @w_hmac : !llvm.ptr
    %w_ecdsa = llvm.mlir.addressof @w_ecdsa : !llvm.ptr
    %sha0 = llvm.call @sh_arg_is(%ctx, %c1, %w_sha256) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %hmac0 = llvm.call @sh_arg_is(%ctx, %c1, %w_hmac) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ecdsa0 = llvm.call @sh_arg_is(%ctx, %c1, %w_ecdsa) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %has3 = arith.cmpi uge, %argc, %c3 : i64
    %has4 = arith.cmpi uge, %argc, %c4 : i64
    %issha = arith.andi %sha0, %has3 : i1
    %ishmac = arith.andi %hmac0, %has4 : i1
    %isecdsa = arith.andi %ecdsa0, %has3 : i1
    %kn0 = arith.ori %bare, %isbench : i1
    %kn1 = arith.ori %kn0, %issha : i1
    %kn2 = arith.ori %kn1, %ishmac : i1
    %known = arith.ori %kn2, %isecdsa : i1
    cf.cond_br %known, ^check, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_vcrypto : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^check:
    cf.cond_br %none, ^nodev, ^run
  ^nodev:
    %f100 = llvm.mlir.addressof @e_vcrypto : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %f100, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^run:
    cf.cond_br %bare, ^show, ^r1
  ^r1:
    %digest = arith.ori %issha, %ishmac : i1
    cf.cond_br %digest, ^digest, ^r2
  ^digest:
    %rd = func.call @vcrypto_digest_cmd(%ctx, %ishmac) : (!llvm.ptr, i1) -> i64
    return %rd : i64
  ^r2:
    cf.cond_br %isecdsa, ^ecdsa, ^bench
  ^ecdsa:
    %re = func.call @vcrypto_ecdsa_cmd(%ctx) : (!llvm.ptr) -> i64
    return %re : i64
  ^bench:
    %rb = func.call @vcrypto_bench(%ctx) : (!llvm.ptr) -> i64
    return %rb : i64
  ^show:
    %cipher = llvm.call @vcrypto_cipher_algos() : () -> i64
    %aead = llvm.call @vcrypto_aead_algos() : () -> i64
    %p101 = llvm.mlir.addressof @s_vcrypto_services : !llvm.ptr
    func.call @str(%ctx, %p101) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %services) : (!llvm.ptr, i64) -> ()
    %p102 = llvm.mlir.addressof @s_open : !llvm.ptr
    func.call @str(%ctx, %p102) : (!llvm.ptr, !llvm.ptr) -> ()
    // Service bits (virtio 1.2 §5.9.5): CIPHER 0, HASH 1, MAC 2, AEAD 3,
    // AKCIPHER 4.
    %c5 = arith.constant 5 : i64
    %sv0 = llvm.mlir.addressof @sv_cipher : !llvm.ptr
    %sv1 = llvm.mlir.addressof @sv_hash : !llvm.ptr
    %sv2 = llvm.mlir.addressof @sv_mac : !llvm.ptr
    %sv3 = llvm.mlir.addressof @sv_aead : !llvm.ptr
    %sv4 = llvm.mlir.addressof @sv_akcipher : !llvm.ptr
    %names = llvm.alloca %c5 x !llvm.ptr : (i64) -> !llvm.ptr
    %n4 = llvm.getelementptr %names[4] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %sv4, %n4 : !llvm.ptr, !llvm.ptr
    %n0 = llvm.getelementptr %names[0] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %n1 = llvm.getelementptr %names[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %n2 = llvm.getelementptr %names[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %n3 = llvm.getelementptr %names[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %sv0, %n0 : !llvm.ptr, !llvm.ptr
    llvm.store %sv1, %n1 : !llvm.ptr, !llvm.ptr
    llvm.store %sv2, %n2 : !llvm.ptr, !llvm.ptr
    llvm.store %sv3, %n3 : !llvm.ptr, !llvm.ptr
    %sp = arith.constant 32 : i8
    %listed = scf.for %b = %c0 to %c5 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %m = arith.shrui %services, %b : i64
      %bit = arith.andi %m, %c1 : i64
      %on = arith.cmpi ne, %bit, %c0 : i64
      scf.if %on {
        %later = arith.cmpi ne, %k, %c0 : i64
        scf.if %later {
          func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
        }
        %np = llvm.getelementptr %names[%b] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %nm = llvm.load %np : !llvm.ptr -> !llvm.ptr
        func.call @str(%ctx, %nm) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %k1 = arith.addi %k, %bit : i64
      scf.yield %k1 : i64
    }
    %p103 = llvm.mlir.addressof @s_cipher_algos : !llvm.ptr
    func.call @str(%ctx, %p103) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %cipher) : (!llvm.ptr, i64) -> ()
    %p104 = llvm.mlir.addressof @s_aead_algos : !llvm.ptr
    func.call @str(%ctx, %p104) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %aead) : (!llvm.ptr, i64) -> ()
    %hash = llvm.call @vcrypto_hash_algos() : () -> i64
    %mac = llvm.call @vcrypto_mac_algos() : () -> i64
    %akc = llvm.call @vcrypto_akcipher_algos() : () -> i64
    %ph = llvm.mlir.addressof @s_hash_algos : !llvm.ptr
    func.call @str(%ctx, %ph) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %hash) : (!llvm.ptr, i64) -> ()
    %pm = llvm.mlir.addressof @s_mac_algos : !llvm.ptr
    func.call @str(%ctx, %pm) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %mac) : (!llvm.ptr, i64) -> ()
    %pa = llvm.mlir.addressof @s_akcipher_algos : !llvm.ptr
    func.call @str(%ctx, %pa) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hex(%ctx, %akc) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }


  // n bytes as lowercase hex.
  func.func private @hexbytes(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %bp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %bp : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      %hexpad3 = llvm.call @sh_puthexpad(%ctx, %v, %c2) : (!llvm.ptr, i64, i64) -> i64
    }
    return
  }

  // vcrypto sha256 <text> (mac false) / vcrypto hmac <key> <text> (mac
  // true): SHA-256 (VIRTIO_CRYPTO_HASH_SHA_256 4) or HMAC-SHA-256
  // (VIRTIO_CRYPTO_MAC_HMAC_SHA_256 4) on the device, checked against the
  // guest's software digest.
  func.func private @vcrypto_digest_cmd(%ctx: !llvm.ptr, %mac: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %cap = arith.constant 1024 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %e_sha = llvm.mlir.addressof @e_vcrypto_sha256 : !llvm.ptr
    %e_mac = llvm.mlir.addressof @e_vcrypto_hmac : !llvm.ptr
    %what = llvm.select %mac, %e_mac, %e_sha : i1, !llvm.ptr
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %nobuf, ^fail(%enomem : i64), ^run
  ^run:
    %first = arith.select %mac, %c3, %c2 : i64
    %n = func.call @sh_arg_join_into(%ctx, %first, %buf, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %key = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %klen = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    %dev = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %sw = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %s = scf.if %mac -> (i64) {
      %x = llvm.call @vcrypto_mac_session(%c4, %key, %klen, %c32, %idp) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @vcrypto_hash_session(%c4, %c32, %idp) : (i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %sbad = arith.cmpi ne, %s, %c0 : i64
    cf.cond_br %sbad, ^freefail(%s : i64), ^op
  ^op:
    %id = llvm.load %idp : !llvm.ptr -> i64
    %e = scf.if %mac -> (i64) {
      %x = llvm.call @vcrypto_mac(%id, %c4, %buf, %n, %dev, %c32) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      func.call @hmac_sha256(%sw, %key, %klen, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      scf.yield %x : i64
    } else {
      %x = llvm.call @vcrypto_hash(%id, %c4, %buf, %n, %dev, %c32) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      func.call @sha256_digest(%sw, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %x : i64
    }
    %service = arith.select %mac, %c2, %c1 : i64
    %d = llvm.call @vcrypto_session_destroy(%service, %id) : (i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %ebad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %ebad, ^fail(%e : i64), ^show
  ^show:
    %l_sha = llvm.mlir.addressof @s_sha256 : !llvm.ptr
    %l_mac = llvm.mlir.addressof @s_hmac256 : !llvm.ptr
    %label = llvm.select %mac, %l_mac, %l_sha : i1, !llvm.ptr
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hexbytes(%ctx, %dev, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %diff = llvm.call @memcmp(%dev, %sw, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %same = arith.cmpi eq, %diff, %z32 : i32
    %m_ok = llvm.mlir.addressof @s_matches : !llvm.ptr
    %m_bad = llvm.mlir.addressof @s_mismatch : !llvm.ptr
    %m = llvm.select %same, %m_ok, %m_bad : i1, !llvm.ptr
    func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    %st = arith.select %same, %c0, %c1 : i64
    return %st : i64
  ^freefail(%fe0: i64):
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^fail(%fe0 : i64)
  ^fail(%fe: i64):
    %rf = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  }

  // vcrypto ecdsa <text>: P-256 signatures across device and guest over
  // h = SHA-256(text) (AKCIPHER ECDSA 2, curve NIST_P256 3).  Status 1 when
  // a signature check disagrees.
  func.func private @vcrypto_ecdsa_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c39 = arith.constant 39 : i64
    %c51 = arith.constant 51 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c72 = arith.constant 72 : i64
    %cap = arith.constant 1024 : i64
    %enomem = arith.constant -12 : i64
    %ekeyrejected = arith.constant -129 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %z8 = arith.constant 0 : i8
    %what = llvm.mlir.addressof @e_vcrypto_ecdsa : !llvm.ptr
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %nobuf, ^fail(%enomem : i64), ^keys
  ^keys:
    %n = func.call @sh_arg_join_into(%ctx, %c2, %buf, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %h = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    func.call @sha256_digest(%h, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %pub = llvm.alloca %c65 x i8 : (i64) -> !llvm.ptr
    // The ECPrivateKey: head (7), scalar (32), tail (12).
    %der = llvm.alloca %c51 x i8 : (i64) -> !llvm.ptr
    %priv = llvm.getelementptr %der[7] : (!llvm.ptr) -> !llvm.ptr, i8
    %kg = func.call @ecdsa_p256_keygen(%priv, %pub) : (!llvm.ptr, !llvm.ptr) -> i64
    %head = llvm.mlir.addressof @ec_der_head : !llvm.ptr
    %tail = llvm.mlir.addressof @ec_der_tail : !llvm.ptr
    %tp = llvm.getelementptr %der[39] : (!llvm.ptr) -> !llvm.ptr, i8
    %x0 = llvm.call @memcpy(%der, %head, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %x1 = llvm.call @memcpy(%tp, %tail, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // Device signature (DER, zero-padded to 72 bytes), checked by the guest.
    %ids = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %s1 = llvm.call @vcrypto_akcipher_session(%c2, %c2, %der, %c51, %c3, %c0, %ids) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %s1bad = arith.cmpi ne, %s1, %c0 : i64
    cf.cond_br %s1bad, ^wipefail(%s1 : i64), ^sign
  ^sign:
    %sid = llvm.load %ids : !llvm.ptr -> i64
    %dsig = llvm.alloca %c72 x i8 : (i64) -> !llvm.ptr
    %x3 = llvm.call @memset(%dsig, %z8, %c72) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %e1 = llvm.call @vcrypto_akcipher(%sid, %c2, %c2, %h, %c32, %dsig, %c72) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %d1 = llvm.call @vcrypto_session_destroy(%c4, %sid) : (i64, i64) -> i64
    %e1bad = arith.cmpi ne, %e1, %c0 : i64
    cf.cond_br %e1bad, ^wipefail(%e1 : i64), ^check1
  ^check1:
    // DER SEQUENCE with a short-form length: 2 + length bytes.
    %lp = llvm.getelementptr %dsig[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %l8 = llvm.load %lp : !llvm.ptr -> i8
    %l = arith.extui %l8 : i8 to i64
    %dlen0 = arith.addi %l, %c2 : i64
    %dlen = arith.minui %dlen0, %c72 : i64
    %c1i = arith.constant 1 : i64
    %v1 = func.call @ecdsa_verify_der(%c1i, %h, %c32, %dsig, %dlen, %pub, %c65) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // Guest signature, checked by the device; then an altered digest.
    %raw = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %gs = func.call @ecdsa_p256_sign(%priv, %h, %c32, %raw) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %x4 = llvm.call @memset(%priv, %z8, %c32) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %gsig = llvm.alloca %c72 x i8 : (i64) -> !llvm.ptr
    %glen = func.call @ecdsa_sig_der(%raw, %gsig, %c72) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %idv = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %s2 = llvm.call @vcrypto_akcipher_session(%c2, %c1, %pub, %c65, %c3, %c0, %idv) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %s2bad = arith.cmpi ne, %s2, %c0 : i64
    cf.cond_br %s2bad, ^fail(%s2 : i64), ^verify
  ^verify:
    %vid = llvm.load %idv : !llvm.ptr -> i64
    %e2 = llvm.call @vcrypto_akcipher(%vid, %c2, %c3, %gsig, %glen, %h, %c32) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %hb = llvm.load %h : !llvm.ptr -> i8
    %one8 = arith.constant 1 : i8
    %hx = arith.xori %hb, %one8 : i8
    llvm.store %hx, %h : i8, !llvm.ptr
    %e3 = llvm.call @vcrypto_akcipher(%vid, %c2, %c3, %gsig, %glen, %h, %c32) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %d2 = llvm.call @vcrypto_session_destroy(%c4, %vid) : (i64, i64) -> i64
    %k1 = arith.cmpi eq, %v1, %c1 : i64
    %k2 = arith.cmpi eq, %e2, %c0 : i64
    %k3 = arith.cmpi eq, %e3, %ekeyrejected : i64
    %k4 = arith.cmpi eq, %gs, %c0 : i64
    %a1 = arith.andi %k1, %k2 : i1
    %a2 = arith.andi %a1, %k3 : i1
    %good = arith.andi %a2, %k4 : i1
    %m_ok = llvm.mlir.addressof @s_ecdsa_ok : !llvm.ptr
    %m_bad = llvm.mlir.addressof @s_ecdsa_bad : !llvm.ptr
    %m = llvm.select %good, %m_ok, %m_bad : i1, !llvm.ptr
    func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    %st = arith.select %good, %c0, %c1 : i64
    return %st : i64
  ^wipefail(%we: i64):
    %x5 = llvm.call @memset(%priv, %z8, %c32) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    cf.br ^fail(%we : i64)
  ^fail(%fe: i64):
    %rf = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  }

  //===-- scsi --------------------------------------------------------------===//

  // "<target>:<lun>" in word i: (address (target << 16) | lun, 1), or
  // (0, 0) when word i is something else.
  func.func private @scsi_addr(%ctx: !llvm.ptr, %i: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %c16383 = arith.constant 16383 : i64
    %colon = arith.constant 58 : i8
    %false = arith.constant false
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %has = arith.cmpi ult, %i, %argc : i64
    %r:2 = scf.if %has -> (i64, i1) {
      %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %n = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
      // Index of the colon, or n.
      %at = scf.for %j = %c0 to %n step %c1 iter_args(%f = %n) -> (i64) : i64 {
        %bp = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %isc = arith.cmpi eq, %b, %colon : i8
        %first = arith.cmpi eq, %f, %n : i64
        %take = arith.andi %isc, %first : i1
        %f2 = arith.select %take, %j, %f : i64
        scf.yield %f2 : i64
      }
      %found = arith.cmpi ult, %at, %n : i64
      %rr:2 = scf.if %found -> (i64, i1) {
        %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %e1 = llvm.call @sh_parse_u64(%a, %at, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %t = llvm.load %out : !llvm.ptr -> i64
        %at1 = arith.addi %at, %c1 : i64
        %lp = llvm.getelementptr %a[%at1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ln = arith.subi %n, %at1 : i64
        %e2 = llvm.call @sh_parse_u64(%lp, %ln, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %l = llvm.load %out : !llvm.ptr -> i64
        %ok1 = arith.cmpi eq, %e1, %c0 : i64
        %ok2 = arith.cmpi eq, %e2, %c0 : i64
        %tok = arith.cmpi ule, %t, %c255 : i64
        %lok = arith.cmpi ule, %l, %c16383 : i64
        %k0 = arith.andi %ok1, %ok2 : i1
        %k1 = arith.andi %tok, %lok : i1
        %ok = arith.andi %k0, %k1 : i1
        %ts = arith.shli %t, %c16 : i64
        %addr = arith.ori %ts, %l : i64
        scf.yield %addr, %ok : i64, i1
      } else {
        scf.yield %c0, %false : i64, i1
      }
      scf.yield %rr#0, %rr#1 : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    return %r#0, %r#1 : i64, i1
  }

  // "<target>:<lun>" of addr.
  func.func private @scsi_put_addr(%ctx: !llvm.ptr, %addr: i64) {
    %c16 = arith.constant 16 : i64
    %c65535 = arith.constant 65535 : i64
    %colon = arith.constant 58 : i8
    %t = arith.shrui %addr, %c16 : i64
    %l = arith.andi %addr, %c65535 : i64
    func.call @num(%ctx, %t) : (!llvm.ptr, i64) -> ()
    func.call @chr(%ctx, %colon) : (!llvm.ptr, i8) -> ()
    func.call @num(%ctx, %l) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @scsi_show(%ctx: !llvm.ptr, %addr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c16 = layout.size @scsi_cdb16
    %null = llvm.mlir.zero : !llvm.ptr
    %capsz = layout.size @scsi_capacity_out
    %cap = llvm.alloca %capsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %p105 = llvm.mlir.addressof @s_scsi : !llvm.ptr
    func.call @str(%ctx, %p105) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @scsi_put_addr(%ctx, %addr) : (!llvm.ptr, i64) -> ()
    %p106 = llvm.mlir.addressof @s_colon : !llvm.ptr
    func.call @str(%ctx, %p106) : (!llvm.ptr, !llvm.ptr) -> ()
    %e = llvm.call @scsi_capacity(%addr, %cap) : (i64, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    scf.if %bad {
      func.call @err(%ctx, %e) : (!llvm.ptr, i64) -> ()
    } else {
      %blocks = layout.load %cap, @scsi_capacity_out::@blocks : !llvm.ptr -> i64
      %bs = layout.load %cap, @scsi_capacity_out::@block_bytes : !llvm.ptr -> i64
      func.call @num(%ctx, %blocks) : (!llvm.ptr, i64) -> ()
      %p107 = llvm.mlir.addressof @s_blocks_of : !llvm.ptr
      func.call @str(%ctx, %p107) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %bs) : (!llvm.ptr, i64) -> ()
      %p108 = llvm.mlir.addressof @s_bytes2 : !llvm.ptr
      func.call @str(%ctx, %p108) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    // TEST UNIT READY (6-byte CDB, no data).
    %cdb = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z8 = arith.constant 0 : i8
    %x = llvm.call @memset(%cdb, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    llvm.call @scsi_cdb_tur(%cdb) : (!llvm.ptr) -> ()
    %isz = layout.size @scsi_sense_info
    %sense = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t = llvm.call @scsi_exec_sense(%addr, %cdb, %c6, %null, %c0, %c0, %sense) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ready = arith.cmpi eq, %t, %c0 : i64
    scf.if %ready {
      %p109 = llvm.mlir.addressof @s_ready : !llvm.ptr
      func.call @str(%ctx, %p109) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %p110 = llvm.mlir.addressof @s_not_ready : !llvm.ptr
      func.call @str(%ctx, %p110) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @err(%ctx, %t) : (!llvm.ptr, i64) -> ()
      // Sense key / ASC / ASCQ (SPC-5 §4.4) when the target sent sense.
      %key = layout.load %sense, @scsi_sense_info::@key : !llvm.ptr -> i64
      %asc = layout.load %sense, @scsi_sense_info::@asc : !llvm.ptr -> i64
      %ascq = layout.load %sense, @scsi_sense_info::@ascq : !llvm.ptr -> i64
      %k0 = arith.ori %key, %asc : i64
      %any = arith.ori %k0, %ascq : i64
      %has = arith.cmpi ne, %any, %c0 : i64
      scf.if %has {
        %ps = llvm.mlir.addressof @s_sense : !llvm.ptr
        func.call @str(%ctx, %ps) : (!llvm.ptr, !llvm.ptr) -> ()
        %c2 = arith.constant 2 : i64
        %slash = arith.constant 47 : i8
        %hexpad4 = llvm.call @sh_puthexpad(%ctx, %key, %c2) : (!llvm.ptr, i64, i64) -> i64
        func.call @chr(%ctx, %slash) : (!llvm.ptr, i8) -> ()
        %hexpad5 = llvm.call @sh_puthexpad(%ctx, %asc, %c2) : (!llvm.ptr, i64, i64) -> i64
        func.call @chr(%ctx, %slash) : (!llvm.ptr, i8) -> ()
        %hexpad6 = llvm.call @sh_puthexpad(%ctx, %ascq, %c2) : (!llvm.ptr, i64, i64) -> i64
      }
      %p111 = llvm.mlir.addressof @s_sp8 : !llvm.ptr
      func.call @str(%ctx, %p111) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %ev = llvm.call @scsi_events() : () -> i64
    %p112 = llvm.mlir.addressof @s_scsi_events : !llvm.ptr
    func.call @str(%ctx, %p112) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %ev) : (!llvm.ptr, i64) -> ()
    // ", timeouts T (query found Q, abort A, lu reset L, nexus reset N,
    // device reset D)"
    %lbl = llvm.alloca %c6 x !llvm.ptr : (i64) -> !llvm.ptr
    %l0 = llvm.mlir.addressof @s_scsi_timeouts : !llvm.ptr
    %l1 = llvm.mlir.addressof @s_eh_counts : !llvm.ptr
    %l2 = llvm.mlir.addressof @s_eh_abort : !llvm.ptr
    %l3 = llvm.mlir.addressof @s_eh_lur : !llvm.ptr
    %l4 = llvm.mlir.addressof @s_eh_nexus : !llvm.ptr
    %l5 = llvm.mlir.addressof @s_eh_dev : !llvm.ptr
    %q0 = llvm.getelementptr %lbl[0] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %q1 = llvm.getelementptr %lbl[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %q2 = llvm.getelementptr %lbl[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %q3 = llvm.getelementptr %lbl[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %q4 = llvm.getelementptr %lbl[4] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %q5 = llvm.getelementptr %lbl[5] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %l0, %q0 : !llvm.ptr, !llvm.ptr
    llvm.store %l1, %q1 : !llvm.ptr, !llvm.ptr
    llvm.store %l2, %q2 : !llvm.ptr, !llvm.ptr
    llvm.store %l3, %q3 : !llvm.ptr, !llvm.ptr
    llvm.store %l4, %q4 : !llvm.ptr, !llvm.ptr
    llvm.store %l5, %q5 : !llvm.ptr, !llvm.ptr
    %c1s = arith.constant 1 : i64
    scf.for %k = %c0 to %c6 step %c1s : i64 {
      %lp = llvm.getelementptr %lbl[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %l = llvm.load %lp : !llvm.ptr -> !llvm.ptr
      func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
      %v = llvm.call @scsi_eh_stat(%k) : (i64) -> i64
      func.call @num(%ctx, %v) : (!llvm.ptr, i64) -> ()
    }
    %rp = arith.constant 41 : i8
    func.call @chr(%ctx, %rp) : (!llvm.ptr, i8) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Hex dump of n bytes: "OOOOOOOO  xx .. xx  ascii", 16 bytes a line.
  func.func private @hexdump(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %sp = arith.constant 32 : i8
    %dot = arith.constant 46 : i8
    %lo = arith.constant 32 : i8
    %hi = arith.constant 126 : i8
    scf.for %o = %c0 to %n step %c16 : i64 {
      %hexpad7 = llvm.call @sh_puthexpad(%ctx, %o, %c8) : (!llvm.ptr, i64, i64) -> i64
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      %rest = arith.subi %n, %o : i64
      %m = arith.minui %rest, %c16 : i64
      scf.for %i = %c0 to %m step %c1 : i64 {
        %at = arith.addi %o, %i : i64
        %bp = llvm.getelementptr %p[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %v = arith.extui %b : i8 to i64
        func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
        %hexpad8 = llvm.call @sh_puthexpad(%ctx, %v, %c2) : (!llvm.ptr, i64, i64) -> i64
      }
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      scf.for %i = %c0 to %m step %c1 : i64 {
        %at = arith.addi %o, %i : i64
        %bp = llvm.getelementptr %p[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %ge = arith.cmpi uge, %b, %lo : i8
        %le = arith.cmpi ule, %b, %hi : i8
        %pr = arith.andi %ge, %le : i1
        %ch = arith.select %pr, %b, %dot : i8
        func.call @chr(%ctx, %ch) : (!llvm.ptr, i8) -> ()
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return
  }

  // Block size of addr's logical unit, or an error.
  func.func private @scsi_block_bytes(%addr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %capsz = layout.size @scsi_capacity_out
    %cap = llvm.alloca %capsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = llvm.call @scsi_capacity(%addr, %cap) : (i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %bs = layout.load %cap, @scsi_capacity_out::@block_bytes : !llvm.ptr -> i64
      scf.yield %bs : i64
    } else {
      scf.yield %e : i64
    }
    return %r : i64
  }

  // scsi [T:L] read <lba> [blocks] (w = index of "read").
  func.func private @scsi_do_read(%ctx: !llvm.ptr, %addr: i64, %w: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %max = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %wl = arith.addi %w, %c1 : i64
    %wn = arith.addi %w, %c2 : i64
    %lim = arith.addi %w, %c3 : i64
    %fits = arith.cmpi ule, %argc, %lim : i64
    %lba:2 = func.call @arg_opt(%ctx, %wl, %max, %c0, %max) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    %given = arith.cmpi ult, %wl, %argc : i64
    %n:2 = func.call @arg_opt(%ctx, %wn, %c1, %c1, %c8) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    %a0 = arith.andi %fits, %given : i1
    %a1 = arith.andi %a0, %lba#1 : i1
    %ok = arith.andi %a1, %n#1 : i1
    cf.cond_br %ok, ^size, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_scsi : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^size:
    %what = llvm.mlir.addressof @e_scsi_read : !llvm.ptr
    %bs = func.call @scsi_block_bytes(%addr) : (i64) -> i64
    %bsbad = arith.cmpi slt, %bs, %c0 : i64
    cf.cond_br %bsbad, ^fail(%bs : i64), ^alloc
  ^alloc:
    %len = arith.muli %bs, %n#0 : i64
    %buf = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %nobuf, ^fail(%enomem : i64), ^read
  ^read:
    %e = llvm.call @scsi_read(%addr, %lba#0, %buf, %n#0) : (i64, i64, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    scf.if %bad {
    } else {
      func.call @hexdump(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.cond_br %bad, ^fail(%e : i64), ^done
  ^done:
    return %c0 : i64
  ^fail(%fe: i64):
    %rf = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  }

  // scsi [T:L] write <lba> <text>: the words after lba joined by single
  // spaces at the start of one zeroed block.
  func.func private @scsi_do_write(%ctx: !llvm.ptr, %addr: i64, %w: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %max = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sp = arith.constant 32 : i8
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %wl = arith.addi %w, %c1 : i64
    %first = arith.addi %w, %c2 : i64
    %text = arith.cmpi ult, %first, %argc : i64
    %lba:2 = func.call @arg_opt(%ctx, %wl, %max, %c0, %max) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    %ok = arith.andi %text, %lba#1 : i1
    cf.cond_br %ok, ^size, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_scsi : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^size:
    %what = llvm.mlir.addressof @e_scsi_write : !llvm.ptr
    %bs = func.call @scsi_block_bytes(%addr) : (i64) -> i64
    %bsbad = arith.cmpi slt, %bs, %c0 : i64
    cf.cond_br %bsbad, ^fail(%bs : i64), ^alloc
  ^alloc:
    %buf = llvm.call @alloc_zeroed(%bs) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %nobuf, ^fail(%enomem : i64), ^fill
  ^fill:
    // Bytes beyond the block are dropped.
    %used = func.call @sh_arg_join_into(%ctx, %first, %buf, %bs) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e = llvm.call @scsi_write(%addr, %lba#0, %buf, %c1) : (i64, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^fail(%e : i64), ^done
  ^done:
    %p113 = llvm.mlir.addressof @s_wrote : !llvm.ptr
    func.call @str(%ctx, %p113) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %bs) : (!llvm.ptr, i64) -> ()
    %p114 = llvm.mlir.addressof @s_bytes_to_lba : !llvm.ptr
    func.call @str(%ctx, %p114) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %lba#0) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^fail(%fe: i64):
    %rf = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  }

  func.func @sh_cmd_scsi(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %reset = arith.constant 5 : i64
    %enodev = arith.constant -19 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %ad:2 = func.call @scsi_addr(%ctx, %c1) : (!llvm.ptr, i64) -> (i64, i1)
    // Index of the subcommand word.
    %w = arith.select %ad#1, %c1, %c0 : i64
    %w1 = arith.addi %w, %c1 : i64
    %bare = arith.cmpi eq, %argc, %w1 : i64
    %only = arith.addi %w1, %c1 : i64
    %single = arith.cmpi eq, %argc, %only : i64
    %w_read = llvm.mlir.addressof @w_read : !llvm.ptr
    %w_write = llvm.mlir.addressof @w_write : !llvm.ptr
    %w_sync = llvm.mlir.addressof @w_sync : !llvm.ptr
    %w_tmf = llvm.mlir.addressof @w_tmf : !llvm.ptr
    %is_read = llvm.call @sh_arg_is(%ctx, %w1, %w_read) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is_write = llvm.call @sh_arg_is(%ctx, %w1, %w_write) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is_sync0 = llvm.call @sh_arg_is(%ctx, %w1, %w_sync) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is_tmf = llvm.call @sh_arg_is(%ctx, %w1, %w_tmf) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is_sync = arith.andi %is_sync0, %single : i1
    %k0 = arith.ori %bare, %is_read : i1
    %k1 = arith.ori %k0, %is_write : i1
    %k2 = arith.ori %k1, %is_sync : i1
    %known = arith.ori %k2, %is_tmf : i1
    cf.cond_br %known, ^check, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_scsi : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^check:
    %present = llvm.call @scsi_present() : () -> i1
    cf.cond_br %present, ^dispatch, ^nodev
  ^nodev:
    %f115 = llvm.mlir.addressof @e_scsi : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %f115, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  ^dispatch:
    %addr = arith.select %ad#1, %ad#0, %c0 : i64
    cf.cond_br %bare, ^show, ^t1
  ^show:
    %rs = func.call @scsi_show(%ctx, %addr) : (!llvm.ptr, i64) -> i64
    return %rs : i64
  ^t1:
    cf.cond_br %is_read, ^read, ^t2
  ^read:
    %rr = func.call @scsi_do_read(%ctx, %addr, %w1) : (!llvm.ptr, i64, i64) -> i64
    return %rr : i64
  ^t2:
    cf.cond_br %is_write, ^write, ^t3
  ^write:
    %rw = func.call @scsi_do_write(%ctx, %addr, %w1) : (!llvm.ptr, i64, i64) -> i64
    return %rw : i64
  ^t3:
    cf.cond_br %is_sync, ^sync, ^tmf
  ^sync:
    %es = llvm.call @scsi_sync(%addr) : (i64) -> i64
    %sbad = arith.cmpi ne, %es, %c0 : i64
    cf.cond_br %sbad, ^sync_fail, ^synced
  ^sync_fail:
    %f116 = llvm.mlir.addressof @e_scsi_sync : !llvm.ptr
    %rsf = llvm.call @sh_fail(%ctx, %f116, %es) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rsf : i64
  ^synced:
    %p117 = llvm.mlir.addressof @s_synchronized : !llvm.ptr
    func.call @str(%ctx, %p117) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^tmf:
    %rt = func.call @scsi_do_tmf(%ctx, %addr, %w1) : (!llvm.ptr, i64, i64) -> i64
    return %rt : i64
  }

  // The tmf function names @tw0 .. @tw10 into t[0..11).
  func.func private @tmf_table(%t: !llvm.ptr) {
    %a0 = llvm.mlir.addressof @tw0 : !llvm.ptr
    %p0 = llvm.getelementptr %t[0] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %a0, %p0 : !llvm.ptr, !llvm.ptr
    %a1 = llvm.mlir.addressof @tw1 : !llvm.ptr
    %p1 = llvm.getelementptr %t[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %a1, %p1 : !llvm.ptr, !llvm.ptr
    %a2 = llvm.mlir.addressof @tw2 : !llvm.ptr
    %p2 = llvm.getelementptr %t[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %a2, %p2 : !llvm.ptr, !llvm.ptr
    %a3 = llvm.mlir.addressof @tw3 : !llvm.ptr
    %p3 = llvm.getelementptr %t[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %a3, %p3 : !llvm.ptr, !llvm.ptr
    %a4 = llvm.mlir.addressof @tw4 : !llvm.ptr
    %p4 = llvm.getelementptr %t[4] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %a4, %p4 : !llvm.ptr, !llvm.ptr
    %a5 = llvm.mlir.addressof @tw5 : !llvm.ptr
    %p5 = llvm.getelementptr %t[5] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %a5, %p5 : !llvm.ptr, !llvm.ptr
    %a6 = llvm.mlir.addressof @tw6 : !llvm.ptr
    %p6 = llvm.getelementptr %t[6] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %a6, %p6 : !llvm.ptr, !llvm.ptr
    %a7 = llvm.mlir.addressof @tw7 : !llvm.ptr
    %p7 = llvm.getelementptr %t[7] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %a7, %p7 : !llvm.ptr, !llvm.ptr
    %a8 = llvm.mlir.addressof @tw8 : !llvm.ptr
    %p8 = llvm.getelementptr %t[8] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %a8, %p8 : !llvm.ptr, !llvm.ptr
    %a9 = llvm.mlir.addressof @tw9 : !llvm.ptr
    %p9 = llvm.getelementptr %t[9] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %a9, %p9 : !llvm.ptr, !llvm.ptr
    %a10 = llvm.mlir.addressof @tw10 : !llvm.ptr
    %p10 = llvm.getelementptr %t[10] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %a10, %p10 : !llvm.ptr, !llvm.ptr
    return
  }

  // Index of word i in the tmf function table, or 11.
  func.func private @tmf_word(%ctx: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %t = llvm.alloca %c11 x !llvm.ptr : (i64) -> !llvm.ptr
    func.call @tmf_table(%t) : (!llvm.ptr) -> ()
    %r = scf.for %k = %c0 to %c11 step %c1 iter_args(%f = %c11) -> (i64) : i64 {
      %wp = llvm.getelementptr %t[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %w = llvm.load %wp : !llvm.ptr -> !llvm.ptr
      %is = llvm.call @sh_arg_is(%ctx, %i, %w) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %first = arith.cmpi eq, %f, %c11 : i64
      %take = arith.andi %is, %first : i1
      %f2 = arith.select %take, %k, %f : i64
      scf.yield %f2 : i64
    }
    return %r : i64
  }

  // Prints tmf function name k (< 11).
  func.func private @tmf_name(%ctx: !llvm.ptr, %k: i64) {
    %c11 = arith.constant 11 : i64
    %t = llvm.alloca %c11 x !llvm.ptr : (i64) -> !llvm.ptr
    func.call @tmf_table(%t) : (!llvm.ptr) -> ()
    %p = llvm.getelementptr %t[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %n = llvm.load %p : !llvm.ptr -> !llvm.ptr
    func.call @str(%ctx, %n) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // The name of a TMF / AN response (virtio 1.2 §5.6.6.2), or
  // "response N".
  func.func private @tmf_response(%ctx: !llvm.ptr, %r: i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %r0 = llvm.mlir.addressof @r_function_complete : !llvm.ptr
    %r3 = llvm.mlir.addressof @r_bad_target : !llvm.ptr
    %r10 = llvm.mlir.addressof @r_function_succeeded : !llvm.ptr
    %r11 = llvm.mlir.addressof @r_function_rejected : !llvm.ptr
    %r12 = llvm.mlir.addressof @r_incorrect_lun : !llvm.ptr
    %is0 = arith.cmpi eq, %r, %c0 : i64
    %is3 = arith.cmpi eq, %r, %c3 : i64
    %is10 = arith.cmpi eq, %r, %c10 : i64
    %is11 = arith.cmpi eq, %r, %c11 : i64
    %is12 = arith.cmpi eq, %r, %c12 : i64
    %n0 = arith.ori %is0, %is3 : i1
    %n1 = arith.ori %n0, %is10 : i1
    %n2 = arith.ori %n1, %is11 : i1
    %named = arith.ori %n2, %is12 : i1
    %m1 = llvm.select %is3, %r3, %r0 : i1, !llvm.ptr
    %m2 = llvm.select %is10, %r10, %m1 : i1, !llvm.ptr
    %m3 = llvm.select %is11, %r11, %m2 : i1, !llvm.ptr
    %m4 = llvm.select %is12, %r12, %m3 : i1, !llvm.ptr
    scf.if %named {
      func.call @str(%ctx, %m4) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %p = llvm.mlir.addressof @s_response : !llvm.ptr
      func.call @str(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @num(%ctx, %r) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // scsi [T:L] tmf <function> [arg] (w = index of "tmf").
  func.func private @scsi_do_tmf(%ctx: !llvm.ptr, %addr: i64, %w: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %max = arith.constant -1 : i64
    %allev = arith.constant 126 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %wf = arith.addi %w, %c1 : i64
    %wa = arith.addi %w, %c2 : i64
    %lim = arith.addi %w, %c3 : i64
    %fits = arith.cmpi ule, %argc, %lim : i64
    %fn = func.call @tmf_word(%ctx, %wf) : (!llvm.ptr, i64) -> i64
    %known = arith.cmpi ult, %fn, %c11 : i64
    %isan0 = arith.cmpi eq, %fn, %c8 : i64
    %isan1 = arith.cmpi eq, %fn, %c9 : i64
    %isan = arith.ori %isan0, %isan1 : i1
    %dflt = arith.select %isan, %allev, %c0 : i64
    %arg:2 = func.call @arg_opt(%ctx, %wa, %dflt, %c0, %max) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i1)
    %a0 = arith.andi %fits, %known : i1
    %ok = arith.andi %a0, %arg#1 : i1
    cf.cond_br %ok, ^go, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_scsi : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^go:
    %what = llvm.mlir.addressof @e_scsi_tmf : !llvm.ptr
    %iseh = arith.cmpi eq, %fn, %c10 : i64
    cf.cond_br %isan, ^an, ^t1
  ^an:
    %act = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %act : i64, !llvm.ptr
    %type = arith.subi %fn, %c7 : i64
    %ra = llvm.call @scsi_an(%addr, %type, %arg#0, %act) : (i64, i64, i64, !llvm.ptr) -> i64
    %abad = arith.cmpi slt, %ra, %c0 : i64
    cf.cond_br %abad, ^fail(%ra : i64), ^an_ok
  ^an_ok:
    %ps = llvm.mlir.addressof @s_tmf : !llvm.ptr
    func.call @str(%ctx, %ps) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @tmf_name(%ctx, %fn) : (!llvm.ptr, i64) -> ()
    %pc = llvm.mlir.addressof @s_colon : !llvm.ptr
    func.call @str(%ctx, %pc) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @tmf_response(%ctx, %ra) : (!llvm.ptr, i64) -> ()
    %pe = llvm.mlir.addressof @s_events_actual : !llvm.ptr
    func.call @str(%ctx, %pe) : (!llvm.ptr, !llvm.ptr) -> ()
    %av = llvm.load %act : !llvm.ptr -> i64
    func.call @hex(%ctx, %av) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^t1:
    cf.cond_br %iseh, ^eh, ^tmf
  ^eh:
    %lv = llvm.call @scsi_eh(%addr, %arg#0) : (i64, i64) -> i64
    %pl = llvm.mlir.addressof @s_eh_level : !llvm.ptr
    func.call @str(%ctx, %pl) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %lv) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^tmf:
    %rt = llvm.call @scsi_tmf(%addr, %fn, %arg#0) : (i64, i64, i64) -> i64
    %tbad = arith.cmpi slt, %rt, %c0 : i64
    cf.cond_br %tbad, ^fail(%rt : i64), ^tmf_ok
  ^tmf_ok:
    %ps2 = llvm.mlir.addressof @s_tmf : !llvm.ptr
    func.call @str(%ctx, %ps2) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @tmf_name(%ctx, %fn) : (!llvm.ptr, i64) -> ()
    %pc2 = llvm.mlir.addressof @s_colon : !llvm.ptr
    func.call @str(%ctx, %pc2) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @tmf_response(%ctx, %rt) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^fail(%fe: i64):
    %rf = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %rf : i64
  }
}
