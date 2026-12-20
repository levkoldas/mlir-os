// virtio-sound driver tests (guest/virtio/snd.mlir).  The device tests run
// against the sound device QEMU attaches (verify cases `snd`, with a WAV
// backend, and `devices`, with the null backend) and skip
// without one.  test_snd_playback plays a 1 kHz sine (S16 mono, 48 kHz,
// amplitude 16000) for 0.5 s; tools/wav_check.py checks the WAV file the
// `snd` case records.  test_snd_play_free covers the non-blocking free
// period query and the playback statistics, test_snd_play_depth the
// queue depth snd_play_open takes; test_snd_adpcm_play feeds an
// IMA ADPCM clip node (media/audio.mlir) to the device.  Failure codes name
// the failing step.
//
// test_snd_ctls (verify `snd-ctls`: vhost-user-snd-pci with controls=on
// served by tools/vhost/snd_backend.py, whose PCM streams the tests above
// also play and record through) covers VIRTIO_SND_F_CTLS: CTL_INFO of the
// five controls, ENUM_ITEMS, READ / WRITE with the device's range and
// access checks, TLV READ / WRITE / COMMAND, and CTL_NOTIFY: switching
// Output Mode to Headphone narrows the volume range, the INFO notify
// makes the cached information stale and snd_ctl_info re-queries it.
// The shell's `snd ctl` lists, sets and reads TLV data of the controls.
module {
  // One period of a 1 kHz sine at 48 kHz: 16000 sin(2 pi i / 48).
  llvm.mlir.global internal constant @sine(dense<[0, 2088, 4141, 6123, 8000, 9740, 11314, 12694, 13856, 14782, 15455, 15863, 16000, 15863, 15455, 14782, 13856, 12694, 11314, 9740, 8000, 6123, 4141, 2088, 0, -2088, -4141, -6123, -8000, -9740, -11314, -12694, -13856, -14782, -15455, -15863, -16000, -15863, -15455, -14782, -13856, -12694, -11314, -9740, -8000, -6123, -4141, -2088]> : tensor<48xi16>) {alignment = 2 : i64} : !llvm.array<48 x i16>
  llvm.mlir.global internal constant @msg_played("snd: played frames \00")
  llvm.mlir.global internal constant @msg_ms(" in ms \00")
  llvm.mlir.global internal constant @msg_cap("snd: captured frames \00")
  llvm.mlir.global internal constant @msg_nocap("snd: capture backend delivered no data before the timeout\0A\00")
  llvm.mlir.global internal constant @skip_nodev("snd: no device\00")
  llvm.mlir.global internal constant @skip_nocapture("snd: no capture stream\00")
  llvm.func @snd_available() -> i1
  llvm.func @snd_status(i64) -> i64
  llvm.func @snd_config(i64) -> i64
  llvm.func @snd_pcm_info(i64, !llvm.ptr) -> i64
  llvm.func @snd_query(i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @snd_pcm_cmd(i64, i64) -> i64
  llvm.func @snd_play_open(i64, i64, i64, i64) -> i64
  llvm.func @snd_play_write(!llvm.ptr, i64) -> i64
  llvm.func @snd_play_close() -> i64
  llvm.func @snd_play_free() -> i64
  llvm.func @snd_play_stat(i64) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @snd_capture_open(i64, i64, i64) -> i64
  llvm.func @snd_capture_read(!llvm.ptr, i64, i64) -> i64
  llvm.func @snd_capture_close() -> i64
  llvm.func @snd_event_dispatch(!llvm.ptr)
  llvm.func @snd_event_count(i64) -> i64
  llvm.func @snd_jack_connected(i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64
  llvm.func @snd_ctl_info(i64, !llvm.ptr) -> i64
  llvm.func @snd_ctl_enum_items(i64, !llvm.ptr, i64) -> i64
  llvm.func @snd_ctl_read(i64, !llvm.ptr) -> i64
  llvm.func @snd_ctl_write(i64, !llvm.ptr) -> i64
  llvm.func @snd_ctl_tlv(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_sh_expect(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.mlir.global internal constant @ctl_vol("Master Playback Volume\00")
  llvm.mlir.global internal constant @ctl_items("Speaker\00Headphone\00Line Out\00")
  llvm.mlir.global internal constant @sh_ctl("snd ctl\00")
  llvm.mlir.global internal constant @sh_ctl_out("ctl 0: Master Playback Volume, integer, volume, access r w tlv-r, range 0..63/1, value 63 40\0Actl 1: Master Playback Switch, boolean, mute, access r w, value 1\0Actl 2: Output Mode, enumerated, undefined, access r w, items Speaker|Headphone|Line Out, value 1 (Headphone)\0Actl 3: Capture Gain, integer64, gain, access r w tlv-r tlv-w tlv-c, range -1000..1000/10, value 250\0Actl 4: Jack Detect, boolean, undefined, access r volatile, value 1\0A\00")
  llvm.mlir.global internal constant @sh_mute("snd ctl 1 0\00")
  llvm.mlir.global internal constant @sh_mute_out("ctl 1: Master Playback Switch, boolean, mute, access r w, value 0\0A\00")
  llvm.mlir.global internal constant @sh_mode("snd ctl 2 0\00")
  llvm.mlir.global internal constant @sh_mode_out("ctl 2: Output Mode, enumerated, undefined, access r w, items Speaker|Headphone|Line Out, value 0 (Speaker)\0A\00")
  llvm.mlir.global internal constant @sh_gain("snd ctl 3 -500\00")
  llvm.mlir.global internal constant @sh_gain_out("ctl 3: Capture Gain, integer64, gain, access r w tlv-r tlv-w tlv-c, range -1000..1000/10, value -500\0A\00")
  llvm.mlir.global internal constant @sh_tlv("snd ctl 0 tlv\00")
  llvm.mlir.global internal constant @sh_tlv_out("ctl 0 tlv: 0x1 0x8 0xffffec78 0x32\0A\00")
  llvm.mlir.global internal constant @sh_ro("snd ctl 4 0\00")
  llvm.mlir.global internal constant @sh_ro_out("snd ctl: EINVAL\0A\00")
  llvm.func @adpcm_decode(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @au_pcm_from_wav(!llvm.ptr, i64, i1) -> !llvm.ptr
  llvm.func @au_pcm_run(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_to_s16(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @adpcm_in("\07\7FU*")
  // Mono IMA ADPCM WAV at 48 kHz: one 8-byte block, header {0, 0} then
  // @adpcm_in (9 frames).
  llvm.mlir.global internal constant @adpcm_wav("RIFF0\00\00\00WAVEfmt \14\00\00\00\11\00\01\00\80\BB\00\00\80\BB\00\00\08\00\04\00\02\00\09\00data\08\00\00\00\00\00\00\00\07\7FU*")

  func.func private @event(%type: i64, %data: i64) {
    %c1 = arith.constant 1 : i64
    %ev = llvm.alloca %c1 x !llvm.array<2 x i32> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %t = arith.trunci %type : i64 to i32
    %d = arith.trunci %data : i64 to i32
    layout.store %t, %ev, @snd_event::@type : i32, !llvm.ptr
    layout.store %d, %ev, @snd_event::@data : i32, !llvm.ptr
    llvm.call @snd_event_dispatch(%ev) : (!llvm.ptr) -> ()
    return
  }
  // First stream with direction dir, or -1.
  func.func private @find_stream(%dir: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = llvm.call @snd_config(%c1) : (i64) -> i64
    %info = llvm.alloca %c1 x !llvm.array<4 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
      %e = llvm.call @snd_pcm_info(%i, %info) : (i64, !llvm.ptr) -> i64
      %d8 = layout.load %info, @snd_pcm_info::@direction : !llvm.ptr -> i8
      %d = arith.extui %d8 : i8 to i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %isd = arith.cmpi eq, %d, %dir : i64
      %none = arith.cmpi slt, %acc, %c0 : i64
      %a0 = arith.andi %ok, %isd : i1
      %take = arith.andi %a0, %none : i1
      %x = arith.select %take, %i, %acc : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @test_snd_status() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ok = arith.constant 32768 : i64
    %bad = arith.constant 32769 : i64
    %ns = arith.constant 32770 : i64
    %ioe = arith.constant 32771 : i64
    %tmo = arith.constant -110 : i64
    %r0 = llvm.call @snd_status(%ok) : (i64) -> i64
    %r1 = llvm.call @snd_status(%bad) : (i64) -> i64
    %r2 = llvm.call @snd_status(%ns) : (i64) -> i64
    %r3 = llvm.call @snd_status(%ioe) : (i64) -> i64
    %r4 = llvm.call @snd_status(%tmo) : (i64) -> i64
    %r5 = llvm.call @snd_status(%c0) : (i64) -> i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %eio = arith.constant -5 : i64
    %a0 = arith.cmpi eq, %r0, %c0 : i64
    %a1 = arith.cmpi eq, %r1, %einval : i64
    %a2 = arith.cmpi eq, %r2, %eopnotsupp : i64
    %a3 = arith.cmpi eq, %r3, %eio : i64
    %a4 = arith.cmpi eq, %r4, %tmo : i64
    %a5 = arith.cmpi eq, %r5, %eio : i64
    %b0 = arith.andi %a0, %a1 : i1
    %b1 = arith.andi %a2, %a3 : i1
    %b2 = arith.andi %a4, %a5 : i1
    %b3 = arith.andi %b0, %b1 : i1
    %all = arith.andi %b3, %b2 : i1
    %r = arith.select %all, %c0, %c1 : i64
    return %r : i64
  }

  // Event handling (§5.14.6.1) with synthetic events: jack state and the
  // per-kind counters.
  func.func @test_snd_events() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c70 = arith.constant 70 : i64
    %conn = arith.constant 4096 : i64
    %disc = arith.constant 4097 : i64
    %period = arith.constant 4352 : i64
    %xrun = arith.constant 4353 : i64
    %junk = arith.constant 7 : i64
    %k0 = llvm.call @snd_event_count(%c0) : (i64) -> i64
    %k1 = llvm.call @snd_event_count(%c1) : (i64) -> i64
    %k2 = llvm.call @snd_event_count(%c2) : (i64) -> i64
    %k3 = llvm.call @snd_event_count(%c3) : (i64) -> i64
    func.call @event(%conn, %c5) : (i64, i64) -> ()
    %on = llvm.call @snd_jack_connected(%c5) : (i64) -> i1
    %other = llvm.call @snd_jack_connected(%c3) : (i64) -> i1
    func.call @event(%disc, %c5) : (i64, i64) -> ()
    %off = llvm.call @snd_jack_connected(%c5) : (i64) -> i1
    func.call @event(%conn, %c70) : (i64, i64) -> ()
    %far = llvm.call @snd_jack_connected(%c70) : (i64) -> i1
    func.call @event(%period, %c0) : (i64, i64) -> ()
    func.call @event(%period, %c1) : (i64, i64) -> ()
    func.call @event(%xrun, %c0) : (i64, i64) -> ()
    func.call @event(%junk, %c0) : (i64, i64) -> ()
    %n0 = llvm.call @snd_event_count(%c0) : (i64) -> i64
    %n1 = llvm.call @snd_event_count(%c1) : (i64) -> i64
    %n2 = llvm.call @snd_event_count(%c2) : (i64) -> i64
    %n3 = llvm.call @snd_event_count(%c3) : (i64) -> i64
    %d0 = arith.subi %n0, %k0 : i64
    %d1 = arith.subi %n1, %k1 : i64
    %d2 = arith.subi %n2, %k2 : i64
    %d3 = arith.subi %n3, %k3 : i64
    %a0 = arith.cmpi eq, %d0, %c2 : i64
    %a1 = arith.cmpi eq, %d1, %c1 : i64
    %a2 = arith.cmpi eq, %d2, %c2 : i64
    %a3 = arith.cmpi eq, %d3, %c1 : i64
    %true = arith.constant true
    %notother = arith.xori %other, %true : i1
    %notoff = arith.xori %off, %true : i1
    %notfar = arith.xori %far, %true : i1
    %b0 = arith.andi %a0, %a1 : i1
    %b1 = arith.andi %a2, %a3 : i1
    %b2 = arith.andi %on, %notother : i1
    %b3 = arith.andi %notoff, %notfar : i1
    %e0 = arith.andi %b0, %b1 : i1
    %e1 = arith.andi %b2, %b3 : i1
    %all = arith.andi %e0, %e1 : i1
    %r = arith.select %all, %c0, %c1 : i64
    return %r : i64
  }

  // PCM_INFO as cached by the probe, the device's BAD_MSG for an item
  // range beyond the configuration, and NOT_SUPP-free stream commands.
  func.func @test_snd_pcm_info() -> i64 attributes {test.cases = "audio,audio-net,devices,hotplug,iommu,iommu-fs,snd,snd-ctls,video,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c32 = arith.constant 32 : i64
    %bad_msg = arith.constant 32769 : i64
    %pcm_info = arith.constant 256 : i64
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^go, ^none
  ^none:
    %why = llvm.mlir.addressof @skip_nodev : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^go:
    %n = llvm.call @snd_config(%c1) : (i64) -> i64
    %has = arith.cmpi uge, %n, %c1 : i64
    cf.cond_br %has, ^out_stream, ^ret(%c1 : i64)
  ^out_stream:
    %s = func.call @find_stream(%c0) : (i64) -> i64
    %found = arith.cmpi sge, %s, %c0 : i64
    cf.cond_br %found, ^caps, ^ret(%c2 : i64)
  ^caps:
    %info = llvm.alloca %c1 x !llvm.array<4 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = llvm.call @snd_pcm_info(%s, %info) : (i64, !llvm.ptr) -> i64
    %formats = layout.load %info, @snd_pcm_info::@formats : !llvm.ptr -> i64
    %rates = layout.load %info, @snd_pcm_info::@rates : !llvm.ptr -> i64
    %chmax8 = layout.load %info, @snd_pcm_info::@channels_max : !llvm.ptr -> i8
    %chmax = arith.extui %chmax8 : i8 to i64
    %fb = arith.shrui %formats, %c5 : i64
    %rb = arith.shrui %rates, %c7 : i64
    %f1 = arith.andi %fb, %c1 : i64
    %r1 = arith.andi %rb, %c1 : i64
    %eok = arith.cmpi eq, %e, %c0 : i64
    %fok = arith.cmpi eq, %f1, %c1 : i64
    %rok = arith.cmpi eq, %r1, %c1 : i64
    %cok = arith.cmpi uge, %chmax, %c1 : i64
    %a0 = arith.andi %eok, %fok : i1
    %a1 = arith.andi %rok, %cok : i1
    %all = arith.andi %a0, %a1 : i1
    cf.cond_br %all, ^range, ^ret(%c3 : i64)
  ^range:
    %resp = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %c36 = arith.constant 36 : i64
    %st = llvm.call @snd_query(%pcm_info, %n, %c1, %c32, %resp, %c36) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %bm = arith.cmpi eq, %st, %bad_msg : i64
    %r = arith.select %bm, %c0, %c4 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // 0.5 s of a 1 kHz sine through the playback API.  The device consumes
  // periods in real time, so the call takes at least ~0.4 s.
  func.func @test_snd_playback() -> i64 attributes {test.cases = "audio,audio-net,devices,hotplug,iommu,iommu-fs,snd,snd-ctls,video,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c48 = arith.constant 48 : i64
    %rate = arith.constant 48000 : i64
    %chunk = arith.constant 960 : i64
    %total = arith.constant 24000 : i64
    %ebusy = arith.constant -16 : i64
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^go, ^none
  ^none:
    %why = llvm.mlir.addressof @skip_nodev : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^go:
    // 960 frames (20 ms) of the sine; 960 is a multiple of 48.
    %buf = llvm.call @alloc_zeroed(%total) : (i64) -> !llvm.ptr
    %sine = llvm.mlir.addressof @sine : !llvm.ptr
    scf.for %i = %c0 to %chunk step %c1 : i64 {
      %k = arith.remui %i, %c48 : i64
      %sp = llvm.getelementptr %sine[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v = llvm.load %sp : !llvm.ptr -> i16
      %dp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %v, %dp : i16, !llvm.ptr
    }
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %o = llvm.call @snd_play_open(%rate, %c1, %c5, %c4) : (i64, i64, i64, i64) -> i64
    %ook = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %ook, ^busy, ^fail(%c1 : i64)
  ^busy:
    %o2 = llvm.call @snd_play_open(%rate, %c1, %c5, %c4) : (i64, i64, i64, i64) -> i64
    %isbusy = arith.cmpi eq, %o2, %ebusy : i64
    %e2 = arith.select %isbusy, %c0, %c2 : i64
    %n = arith.divui %total, %chunk : i64
    %bad = scf.for %j = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %w = llvm.call @snd_play_write(%buf, %chunk) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %w, %chunk : i64
      %inc = arith.select %ok, %c0, %c1 : i64
      %a = arith.addi %acc, %inc : i64
      scf.yield %a : i64
    }
    %wok = arith.cmpi eq, %bad, %c0 : i64
    %e3a = arith.select %wok, %c0, %c3 : i64
    %clean2 = arith.cmpi eq, %e2, %c0 : i64
    %e3 = arith.select %clean2, %e3a, %e2 : i64
    %cl = llvm.call @snd_play_close() : () -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %clok = arith.cmpi eq, %cl, %c0 : i64
    %clean3 = arith.cmpi eq, %e3, %c0 : i64
    %e4a = arith.select %clok, %c0, %c4 : i64
    %e4 = arith.select %clean3, %e4a, %e3 : i64
    %dt = arith.subi %t1, %t0 : i64
    %mil = arith.constant 1000000 : i64
    %ms = arith.divui %dt, %mil : i64
    %m = llvm.mlir.addressof @msg_played : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%total) : (i64) -> ()
    %mm = llvm.mlir.addressof @msg_ms : !llvm.ptr
    llvm.call @puts(%mm) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ms) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %min = arith.constant 400 : i64
    %paced = arith.cmpi uge, %ms, %min : i64
    %c6 = arith.constant 6 : i64
    %clean4 = arith.cmpi eq, %e4, %c0 : i64
    %e5a = arith.select %paced, %c0, %c6 : i64
    %e5 = arith.select %clean4, %e5a, %e4 : i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e5 : i64
  ^fail(%x: i64):
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %x : i64
  }

  // Capture stream: open (SET_PARAMS, PREPARE, periods queued, START), a
  // read, close (STOP, RELEASE returns every queued period).  A backend
  // without input (QEMU's wav audiodev) never fills a period, so the read
  // then times out; with one (the null backend) it returns frames.
  func.func @test_snd_capture() -> i64 attributes {test.cases = "audio,audio-net,devices,hotplug,iommu,iommu-fs,snd,snd-ctls,video,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %rate = arith.constant 48000 : i64
    %frames = arith.constant 2400 : i64
    %bytes = arith.constant 4800 : i64
    %timeout = arith.constant 1000000000 : i64
    %etimedout = arith.constant -110 : i64
    %avail = llvm.call @snd_available() : () -> i1
    %s = func.call @find_stream(%c1) : (i64) -> i64
    %has = arith.cmpi sge, %s, %c0 : i64
    %run = arith.andi %avail, %has : i1
    cf.cond_br %run, ^go, ^none
  ^none:
    %wdev = llvm.mlir.addressof @skip_nodev : !llvm.ptr
    %wcap = llvm.mlir.addressof @skip_nocapture : !llvm.ptr
    %why = llvm.select %avail, %wcap, %wdev : i1, !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^go:
    %o = llvm.call @snd_capture_open(%rate, %c1, %c5) : (i64, i64, i64) -> i64
    %ook = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %ook, ^read, ^ret(%c1 : i64)
  ^read:
    %buf = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %r = llvm.call @snd_capture_read(%buf, %frames, %timeout) : (!llvm.ptr, i64, i64) -> i64
    %got = arith.cmpi sgt, %r, %c0 : i64
    %inb = arith.cmpi sle, %r, %frames : i64
    %data = arith.andi %got, %inb : i1
    %tmo = arith.cmpi eq, %r, %etimedout : i64
    scf.if %data {
      %m = llvm.mlir.addressof @msg_cap : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%r) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    scf.if %tmo {
      %m = llvm.mlir.addressof @msg_nocap : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    }
    %valid = arith.ori %data, %tmo : i1
    %e1 = arith.select %valid, %c0, %c2 : i64
    %cl = llvm.call @snd_capture_close() : () -> i64
    %clok = arith.cmpi eq, %cl, %c0 : i64
    %clean = arith.cmpi eq, %e1, %c0 : i64
    %e2a = arith.select %clok, %c0, %c3 : i64
    %e2 = arith.select %clean, %e2a, %e1 : i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^ret(%e2 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // The native audio path into the device: IMA ADPCM decoded into a clip
  // node (media/audio.mlir), rendered as f32 and converted back to S16
  // exactly, then played as S16 mono frames.
  func.func @test_snd_adpcm_play() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %rate = arith.constant 48000 : i64
    %false = arith.constant false
    %c9 = arith.constant 9 : i64
    %dec = llvm.alloca %c9 x i16 : (i64) -> !llvm.ptr
    %f32 = llvm.alloca %c1 x !llvm.array<16 x f32> : (i64) -> !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.array<16 x i16> : (i64) -> !llvm.ptr
    %in = llvm.mlir.addressof @adpcm_in : !llvm.ptr
    // Reference: the header's sample 0, then the 8 decoded samples.
    %st = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %sti = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %st : i64, !llvm.ptr
    llvm.store %c0, %sti : i64, !llvm.ptr
    %z16 = arith.constant 0 : i16
    llvm.store %z16, %dec : i16, !llvm.ptr
    %dec1 = llvm.getelementptr %dec[1] : (!llvm.ptr) -> !llvm.ptr, i16
    %nd0 = llvm.call @adpcm_decode(%in, %c4, %dec1, %c1, %st) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %nd = arith.addi %nd0, %c1 : i64
    %wav = llvm.mlir.addressof @adpcm_wav : !llvm.ptr
    %wlen = arith.constant 56 : i64
    %clip = llvm.call @au_pcm_from_wav(%wav, %wlen, %false) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    // 16 frames from a 9-frame one-shot clip: 9 samples, then silence.
    %n = llvm.call @au_pcm_run(%clip, %f32, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @free(%clip) : (!llvm.ptr) -> ()
    %cl = llvm.call @au_to_s16(%f32, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %diff = scf.for %i = %c0 to %c16 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %tail = arith.cmpi uge, %i, %c9 : i64
      %q = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %b = llvm.load %q : !llvm.ptr -> i16
      %a = scf.if %tail -> (i16) {
        %z = arith.constant 0 : i16
        scf.yield %z : i16
      } else {
        %p = llvm.getelementptr %dec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %v = llvm.load %p : !llvm.ptr -> i16
        scf.yield %v : i16
      }
      %ne = arith.cmpi ne, %a, %b : i16
      %inc = arith.select %ne, %c1, %c0 : i64
      %x = arith.addi %acc, %inc : i64
      scf.yield %x : i64
    }
    %n8 = arith.cmpi eq, %n, %c9 : i64
    %nd8 = arith.cmpi eq, %nd, %c9 : i64
    %same = arith.cmpi eq, %diff, %c0 : i64
    %noclip = arith.cmpi eq, %cl, %c0 : i64
    %k0 = arith.andi %n8, %nd8 : i1
    %k1 = arith.andi %same, %noclip : i1
    %pathok = arith.andi %k0, %k1 : i1
    cf.cond_br %pathok, ^device, ^ret(%c1 : i64)
  ^device:
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^play, ^ret(%c0 : i64)
  ^play:
    %o = llvm.call @snd_play_open(%rate, %c1, %c5, %c4) : (i64, i64, i64, i64) -> i64
    %ook = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %ook, ^write, ^ret(%c2 : i64)
  ^write:
    %wr = llvm.call @snd_play_write(%out, %c16) : (!llvm.ptr, i64) -> i64
    %cls = llvm.call @snd_play_close() : () -> i64
    %wok = arith.cmpi eq, %wr, %c16 : i64
    %clok = arith.cmpi eq, %cls, %c0 : i64
    %e = arith.select %clok, %c0, %c4 : i64
    %r = arith.select %wok, %e, %c3 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Paced playback: snd_play_free counts free periods without blocking,
  // playback starts when the fourth period is queued, completed periods
  // are collected by polling, and the statistics count every period with
  // no underrun (the closing drain is excluded).
  func.func @test_snd_play_free() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,smt,snd-ctls,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %rate = arith.constant 48000 : i64
    %period = arith.constant 960 : i64
    %einval = arith.constant -22 : i64
    %closed = llvm.call @snd_play_free() : () -> i64
    %cok = arith.cmpi eq, %closed, %einval : i64
    cf.cond_br %cok, ^device, ^ret(%c1 : i64)
  ^device:
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^open, ^ret(%c0 : i64)
  ^open:
    %o = llvm.call @snd_play_open(%rate, %c1, %c5, %c4) : (i64, i64, i64, i64) -> i64
    %ook = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %ook, ^fill, ^ret(%c2 : i64)
  ^fill:
    %bytes = arith.constant 1920 : i64
    %buf = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %f0 = llvm.call @snd_play_free() : () -> i64
    %w1 = llvm.call @snd_play_write(%buf, %period) : (!llvm.ptr, i64) -> i64
    %w2 = llvm.call @snd_play_write(%buf, %period) : (!llvm.ptr, i64) -> i64
    %f2 = llvm.call @snd_play_free() : () -> i64
    %w3 = llvm.call @snd_play_write(%buf, %period) : (!llvm.ptr, i64) -> i64
    %w4 = llvm.call @snd_play_write(%buf, %period) : (!llvm.ptr, i64) -> i64
    %k0 = arith.cmpi eq, %f0, %c4 : i64
    %k1 = arith.cmpi eq, %f2, %c2 : i64
    %k2 = arith.cmpi eq, %w4, %period : i64
    %k01 = arith.andi %k0, %k1 : i1
    %kok = arith.andi %k01, %k2 : i1
    cf.cond_br %kok, ^poll, ^close(%c3 : i64)
  ^poll:
    // The device consumes a period within 20 ms of starting; poll 1 s.
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %limit = arith.constant 1000000000 : i64
    %deadline = arith.addi %t0, %limit : i64
    %fp = scf.while (%f = %c0) : (i64) -> i64 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %deadline : i64
      %none = arith.cmpi eq, %f, %c0 : i64
      %go = arith.andi %early, %none : i1
      scf.condition(%go) %f : i64
    } do {
    ^bb0(%f1: i64):
      %nap = arith.constant 2000000 : i64
      %sl = llvm.call @sleep_ns(%nap) : (i64) -> i1
      %x = llvm.call @snd_play_free() : () -> i64
      scf.yield %x : i64
    }
    %done = llvm.call @snd_play_stat(%c0) : (i64) -> i64
    %pk0 = arith.cmpi sgt, %fp, %c0 : i64
    %pk1 = arith.cmpi sge, %done, %fp : i64
    %pok = arith.andi %pk0, %pk1 : i1
    cf.cond_br %pok, ^close(%c0 : i64), ^close(%c4 : i64)
  ^close(%e: i64):
    %cl = llvm.call @snd_play_close() : () -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %clok = arith.cmpi eq, %cl, %c0 : i64
    %clean = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %clean, ^stats, ^ret(%e : i64)
  ^stats:
    cf.cond_br %clok, ^count, ^ret(%c5 : i64)
  ^count:
    %all = llvm.call @snd_play_stat(%c0) : (i64) -> i64
    %under = llvm.call @snd_play_stat(%c1) : (i64) -> i64
    // Keys 3 (submitted) and 4 (last completion time) exist; 5 does not.
    %c5k = arith.constant 5 : i64
    %bad = llvm.call @snd_play_stat(%c5k) : (i64) -> i64
    %a4 = arith.cmpi eq, %all, %c4 : i64
    %u0 = arith.cmpi eq, %under, %c0 : i64
    %bk = arith.cmpi eq, %bad, %einval : i64
    %r0 = arith.select %bk, %c0, %c8 : i64
    %r1 = arith.select %u0, %r0, %c7 : i64
    %r = arith.select %a4, %r1, %c6 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Queue depth: snd_play_open takes 2..SND_PLAY_MAX_PERIODS (16)
  // periods; a 16-deep stream reports 16 free periods, holds 15 written
  // periods without starting, starts (PCM_START, statistic 4) at the 16th,
  // and drains on close.
  func.func @test_snd_play_depth() -> i64 attributes {test.cases = "base,snd"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %rate = arith.constant 48000 : i64
    %period = arith.constant 960 : i64
    %einval = arith.constant -22 : i64
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^range, ^ret(%c0 : i64)
  ^range:
    %b1 = llvm.call @snd_play_open(%rate, %c1, %c5, %c1) : (i64, i64, i64, i64) -> i64
    %b17 = llvm.call @snd_play_open(%rate, %c1, %c5, %c17) : (i64, i64, i64, i64) -> i64
    %r1 = arith.cmpi eq, %b1, %einval : i64
    %r17 = arith.cmpi eq, %b17, %einval : i64
    %rok = arith.andi %r1, %r17 : i1
    cf.cond_br %rok, ^open, ^ret(%c1 : i64)
  ^open:
    %o = llvm.call @snd_play_open(%rate, %c1, %c5, %c16) : (i64, i64, i64, i64) -> i64
    %ook = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %ook, ^fill, ^ret(%c2 : i64)
  ^fill:
    %bytes = arith.constant 1920 : i64
    %buf = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %f0 = llvm.call @snd_play_free() : () -> i64
    %bad = scf.for %j = %c0 to %c15 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %w = llvm.call @snd_play_write(%buf, %period) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %w, %period : i64
      %inc = arith.select %ok, %c0, %c1 : i64
      %a = arith.addi %acc, %inc : i64
      scf.yield %a : i64
    }
    %f15 = llvm.call @snd_play_free() : () -> i64
    %st15 = llvm.call @snd_play_stat(%c4) : (i64) -> i64
    %w16 = llvm.call @snd_play_write(%buf, %period) : (!llvm.ptr, i64) -> i64
    %st16 = llvm.call @snd_play_stat(%c4) : (i64) -> i64
    %k0 = arith.cmpi eq, %f0, %c16 : i64
    %k1 = arith.cmpi eq, %bad, %c0 : i64
    %k2 = arith.cmpi eq, %f15, %c1 : i64
    %k3 = arith.cmpi eq, %st15, %c0 : i64
    %k4 = arith.cmpi eq, %w16, %period : i64
    %k5 = arith.cmpi ne, %st16, %c0 : i64
    %k01 = arith.andi %k0, %k1 : i1
    %k23 = arith.andi %k2, %k3 : i1
    %k45 = arith.andi %k4, %k5 : i1
    %k03 = arith.andi %k01, %k23 : i1
    %kok = arith.andi %k03, %k45 : i1
    %e = arith.select %kok, %c0, %c3 : i64
    %cl = llvm.call @snd_play_close() : () -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %clok = arith.cmpi eq, %cl, %c0 : i64
    %ce = arith.select %clok, %c0, %c4 : i64
    %clean = arith.cmpi eq, %e, %c0 : i64
    %r = arith.select %clean, %ce, %e : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  //===-- control elements (case snd-ctls) ------------------------------===//

  // Writes {a, b} as two le32 members (zero-padded 512-byte value) to
  // control id.
  func.func private @ctl_put2(%id: i64, %a: i64, %b: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c512 = arith.constant 512 : i64
    %z8 = arith.constant 0 : i8
    %v = llvm.alloca %c1 x !llvm.array<64 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%v, %z8, %c512) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %a32 = arith.trunci %a : i64 to i32
    %b32 = arith.trunci %b : i64 to i32
    llvm.store %a32, %v : i32, !llvm.ptr
    %vb = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i32
    llvm.store %b32, %vb : i32, !llvm.ptr
    %r = llvm.call @snd_ctl_write(%id, %v) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // Members 0 and 1 (le32, sign-extended) of control id, or the error
  // twice.
  func.func private @ctl_get2(%id: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %v = llvm.alloca %c1 x !llvm.array<64 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = llvm.call @snd_ctl_read(%id, %v) : (i64, !llvm.ptr) -> i64
    %a32 = llvm.load %v : !llvm.ptr -> i32
    %vb = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %b32 = llvm.load %vb : !llvm.ptr -> i32
    %a = arith.extsi %a32 : i32 to i64
    %b = arith.extsi %b32 : i32 to i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %ra = arith.select %bad, %e, %a : i64
    %rb = arith.select %bad, %e, %b : i64
    return %ra, %rb : i64, i64
  }

  // Field `max` of control id's integer range (info re-read), or the
  // error.
  func.func private @ctl_max(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %info = llvm.alloca %c12 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = llvm.call @snd_ctl_info(%id, %info) : (i64, !llvm.ptr) -> i64
    %val = layout.addr %info, @snd_ctl_info::@value : !llvm.ptr
    %mx32 = layout.load %val, @snd_ctl_int::@max : !llvm.ptr -> i32
    %mx = arith.extsi %mx32 : i32 to i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %r = arith.select %bad, %e, %mx : i64
    return %r : i64
  }

  // Waits (10 ms polls, at most 5 s) until at least `want` control notify
  // events were counted.
  func.func private @wait_notifies(%want: i64) -> i1 {
    %c4 = arith.constant 4 : i64
    %nap = arith.constant 10000000 : i64
    %span = arith.constant 5000000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %span : i64
    %r = scf.while (%x = %c4) : (i64) -> i1 {
      %n = llvm.call @snd_event_count(%c4) : (i64) -> i64
      %enough = arith.cmpi sge, %n, %want : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sgt, %now, %dl : i64
      %stop = arith.ori %enough, %late : i1
      %true = arith.constant true
      %go = arith.xori %stop, %true : i1
      scf.if %go {
        %sl = llvm.call @sleep_ns(%nap) : (i64) -> i1
      }
      scf.condition(%go) %enough : i1
    } do {
    ^bb0(%y: i1):
      scf.yield %c4 : i64
    }
    return %r : i1
  }

  func.func @test_snd_ctls() -> i64 attributes {test.cases = "snd-ctls"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %c22 = arith.constant 22 : i64
    %c100 = arith.constant 100 : i64
    %c40 = arith.constant 40 : i64
    %einval = arith.constant -22 : i64
    %z32 = arith.constant 0 : i32
    %z8t = arith.constant 0 : i8
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^go, ^ret(%c1 : i64)
  ^go:
    %n = llvm.call @snd_config(%c3) : (i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %n, %c5, %c1) : (i64, i64, i64, i64) -> i64
    // CTL_INFO of the volume.
    %info = llvm.alloca %c12 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ie = llvm.call @snd_ctl_info(%c0, %info) : (i64, !llvm.ptr) -> i64
    %name = layout.addr %info, @snd_ctl_info::@name : !llvm.ptr
    %vn = llvm.mlir.addressof @ctl_vol : !llvm.ptr
    %nd = llvm.call @memcmp(%name, %vn, %c22) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %nok = arith.cmpi eq, %nd, %z32 : i32
    %t32 = layout.load %info, @snd_ctl_info::@type : !llvm.ptr -> i32
    %r32 = layout.load %info, @snd_ctl_info::@role : !llvm.ptr -> i32
    %ac32 = layout.load %info, @snd_ctl_info::@access : !llvm.ptr -> i32
    %cn32 = layout.load %info, @snd_ctl_info::@count : !llvm.ptr -> i32
    %t = arith.extui %t32 : i32 to i64
    %ro = arith.extui %r32 : i32 to i64
    %ac = arith.extui %ac32 : i32 to i64
    %cn = arith.extui %cn32 : i32 to i64
    %mx = func.call @ctl_max(%c0) : (i64) -> i64
    %a2a = func.call @t_expect_eq(%a1, %ie, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %a2b = func.call @t_expect(%a2a, %nok, %c2) : (i64, i1, i64) -> i64
    %a2c = func.call @t_expect_eq(%a2b, %t, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %a2d = func.call @t_expect_eq(%a2c, %ro, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %c19 = arith.constant 19 : i64
    %a2e = func.call @t_expect_eq(%a2d, %ac, %c19, %c2) : (i64, i64, i64, i64) -> i64
    %a2f = func.call @t_expect_eq(%a2e, %cn, %c2, %c2) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a2f, %mx, %c100, %c2) : (i64, i64, i64, i64) -> i64
    // ENUM_ITEMS of Output Mode.
    %items = llvm.alloca %c3 x !llvm.array<44 x i8> : (i64) -> !llvm.ptr
    %ni = llvm.call @snd_ctl_enum_items(%c2, %items, %c3) : (i64, !llvm.ptr, i64) -> i64
    %want = llvm.mlir.addressof @ctl_items : !llvm.ptr
    %c44 = arith.constant 44 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c9 = arith.constant 9 : i64
    %i1p = llvm.getelementptr %items[%c44] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c88 = arith.constant 88 : i64
    %i2p = llvm.getelementptr %items[%c88] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w1p = llvm.getelementptr %want[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c18 = arith.constant 18 : i64
    %w2p = llvm.getelementptr %want[%c18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d0 = llvm.call @memcmp(%items, %want, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %d1 = llvm.call @memcmp(%i1p, %w1p, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %d2 = llvm.call @memcmp(%i2p, %w2p, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e0 = arith.cmpi eq, %d0, %z32 : i32
    %e1 = arith.cmpi eq, %d1, %z32 : i32
    %e2 = arith.cmpi eq, %d2, %z32 : i32
    %e01 = arith.andi %e0, %e1 : i1
    %eall = arith.andi %e01, %e2 : i1
    %a3a = func.call @t_expect_eq(%a2, %ni, %c3, %c3) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect(%a3a, %eall, %c3) : (i64, i1, i64) -> i64
    // ENUM_ITEMS of a non-enumerated control.
    %nv = llvm.call @snd_ctl_enum_items(%c0, %items, %c3) : (i64, !llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %nv, %einval, %c4) : (i64, i64, i64, i64) -> i64
    // READ / WRITE, range and access checks by the device.
    %v:2 = func.call @ctl_get2(%c0) : (i64) -> (i64, i64)
    %c80 = arith.constant 80 : i64
    %a5a = func.call @t_expect_eq(%a4, %v#0, %c80, %c5) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a5a, %v#1, %c80, %c5) : (i64, i64, i64, i64) -> i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %w0 = func.call @ctl_put2(%c0, %c50, %c60) : (i64, i64, i64) -> i64
    %v2:2 = func.call @ctl_get2(%c0) : (i64) -> (i64, i64)
    %c6 = arith.constant 6 : i64
    %a6a = func.call @t_expect_eq(%a5, %w0, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %a6b = func.call @t_expect_eq(%a6a, %v2#0, %c50, %c6) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a6b, %v2#1, %c60, %c6) : (i64, i64, i64, i64) -> i64
    %c101 = arith.constant 101 : i64
    %wr = func.call @ctl_put2(%c0, %c101, %c0) : (i64, i64, i64) -> i64
    %c7 = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %wr, %einval, %c7) : (i64, i64, i64, i64) -> i64
    %wro = func.call @ctl_put2(%c4, %c0, %c0) : (i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %wro, %einval, %c8) : (i64, i64, i64, i64) -> i64
    // TLV: the volume's DB_SCALE {1, 8, -5000, 50}; Capture Gain's TLV
    // replaced, read back, and a command; no command right on the volume.
    %tlv = llvm.alloca %c4 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c32 = arith.constant 32 : i64
    %c16 = arith.constant 16 : i64
    %tlv_read = arith.constant 772 : i64
    %tlv_write = arith.constant 773 : i64
    %tlv_cmd = arith.constant 774 : i64
    %tn = llvm.call @snd_ctl_tlv(%tlv_read, %c0, %tlv, %c32) : (i64, i64, !llvm.ptr, i64) -> i64
    %tw0 = llvm.load %tlv : !llvm.ptr -> i64
    %tw1p = llvm.getelementptr %tlv[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %tw1 = llvm.load %tw1p : !llvm.ptr -> i64
    // {1, 8} and {-5000, 50} as two le32 pairs.
    %want0 = arith.constant 34359738369 : i64
    %want1 = arith.constant 219043327096 : i64
    %a9a = func.call @t_expect_eq(%a8, %tn, %c16, %c9) : (i64, i64, i64, i64) -> i64
    %a9b = func.call @t_expect_eq(%a9a, %tw0, %want0, %c9) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a9b, %tw1, %want1, %c9) : (i64, i64, i64, i64) -> i64
    // {1, 8, -1500, 20}
    %neww1 = arith.constant 90194311716 : i64
    llvm.store %want0, %tlv : i64, !llvm.ptr
    llvm.store %neww1, %tw1p : i64, !llvm.ptr
    %tws = llvm.call @snd_ctl_tlv(%tlv_write, %c3, %tlv, %c16) : (i64, i64, !llvm.ptr, i64) -> i64
    "llvm.intr.memset"(%tlv, %z8t, %c32) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %trn = llvm.call @snd_ctl_tlv(%tlv_read, %c3, %tlv, %c32) : (i64, i64, !llvm.ptr, i64) -> i64
    %rw1 = llvm.load %tw1p : !llvm.ptr -> i64
    %a10a = func.call @t_expect_eq(%a9, %tws, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %a10b = func.call @t_expect_eq(%a10a, %trn, %c16, %c10) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a10b, %rw1, %neww1, %c10) : (i64, i64, i64, i64) -> i64
    // Command {0x10, 4, 7}.
    %cmd0 = arith.constant 17179869200 : i64
    llvm.store %cmd0, %tlv : i64, !llvm.ptr
    llvm.store %c7, %tw1p : i64, !llvm.ptr
    %c11 = arith.constant 11 : i64
    %tc = llvm.call @snd_ctl_tlv(%tlv_cmd, %c3, %tlv, %c12) : (i64, i64, !llvm.ptr, i64) -> i64
    %a11 = func.call @t_expect_eq(%a10, %tc, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %tc0 = llvm.call @snd_ctl_tlv(%tlv_cmd, %c0, %tlv, %c12) : (i64, i64, !llvm.ptr, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %tc0, %einval, %c12) : (i64, i64, i64, i64) -> i64
    // CTL_NOTIFY: volume {100, 40}, then Output Mode = Headphone narrows
    // the volume to 0..63 (notify INFO + VALUE: clamped to {63, 40}).
    %w100 = func.call @ctl_put2(%c0, %c100, %c40) : (i64, i64, i64) -> i64
    %k0 = llvm.call @snd_event_count(%c4) : (i64) -> i64
    %wm = func.call @ctl_put2(%c2, %c1, %c0) : (i64, i64, i64) -> i64
    %k2 = arith.addi %k0, %c2 : i64
    %seen = func.call @wait_notifies(%k2) : (i64) -> i1
    %c13 = arith.constant 13 : i64
    %a13a = func.call @t_expect_eq(%a12, %w100, %c0, %c13) : (i64, i64, i64, i64) -> i64
    %a13b = func.call @t_expect_eq(%a13a, %wm, %c0, %c13) : (i64, i64, i64, i64) -> i64
    %a13 = func.call @t_expect(%a13b, %seen, %c13) : (i64, i1, i64) -> i64
    %mx2 = func.call @ctl_max(%c0) : (i64) -> i64
    %c63 = arith.constant 63 : i64
    %c14 = arith.constant 14 : i64
    %a14 = func.call @t_expect_eq(%a13, %mx2, %c63, %c14) : (i64, i64, i64, i64) -> i64
    %v3:2 = func.call @ctl_get2(%c0) : (i64) -> (i64, i64)
    %c15 = arith.constant 15 : i64
    %a15a = func.call @t_expect_eq(%a14, %v3#0, %c63, %c15) : (i64, i64, i64, i64) -> i64
    %a15 = func.call @t_expect_eq(%a15a, %v3#1, %c40, %c15) : (i64, i64, i64, i64) -> i64
    // The shell: list, set, TLV, a refused write; Output Mode back to
    // Speaker.
    %l1 = llvm.mlir.addressof @sh_ctl : !llvm.ptr
    %o1 = llvm.mlir.addressof @sh_ctl_out : !llvm.ptr
    %s1 = func.call @t_sh_expect(%l1, %c0, %o1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c20 = arith.constant 20 : i64
    %b1 = func.call @t_expect(%a15, %s1, %c20) : (i64, i1, i64) -> i64
    %l2 = llvm.mlir.addressof @sh_mute : !llvm.ptr
    %o2 = llvm.mlir.addressof @sh_mute_out : !llvm.ptr
    %s2 = func.call @t_sh_expect(%l2, %c0, %o2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c21 = arith.constant 21 : i64
    %b2 = func.call @t_expect(%b1, %s2, %c21) : (i64, i1, i64) -> i64
    %l3 = llvm.mlir.addressof @sh_gain : !llvm.ptr
    %o3 = llvm.mlir.addressof @sh_gain_out : !llvm.ptr
    %s3 = func.call @t_sh_expect(%l3, %c0, %o3) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c22b = arith.constant 22 : i64
    %b3 = func.call @t_expect(%b2, %s3, %c22b) : (i64, i1, i64) -> i64
    %l4 = llvm.mlir.addressof @sh_tlv : !llvm.ptr
    %o4 = llvm.mlir.addressof @sh_tlv_out : !llvm.ptr
    %s4 = func.call @t_sh_expect(%l4, %c0, %o4) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c23 = arith.constant 23 : i64
    %b4 = func.call @t_expect(%b3, %s4, %c23) : (i64, i1, i64) -> i64
    %l5 = llvm.mlir.addressof @sh_ro : !llvm.ptr
    %o5 = llvm.mlir.addressof @sh_ro_out : !llvm.ptr
    %s5 = func.call @t_sh_expect(%l5, %c1, %o5) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c24 = arith.constant 24 : i64
    %b5 = func.call @t_expect(%b4, %s5, %c24) : (i64, i1, i64) -> i64
    %l6 = llvm.mlir.addressof @sh_mode : !llvm.ptr
    %o6 = llvm.mlir.addressof @sh_mode_out : !llvm.ptr
    %s6 = func.call @t_sh_expect(%l6, %c0, %o6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c25 = arith.constant 25 : i64
    %b6 = func.call @t_expect(%b5, %s6, %c25) : (i64, i1, i64) -> i64
    cf.br ^ret(%b6 : i64)
  ^ret(%x: i64):
    return %x : i64
  }
}
