// Network audio through the shell (verify case `audio-net`, which provides
// virtio-sound recording to a WAV file and QEMU's user network with a
// hostfwd rule to UDP 5004; see tools/cases/audio-net.sh).
//   test_play_net  (named to run after test_audio_tap, which inspects the
//       end of the mix test's playback) the negotiated device formats of
//       QEMU's virtio-sound (au_sink_negotiate, media/sink.mlir): 48 kHz
//       stereo with no preference gives FLOAT; 8 kHz mono S16 (a
//       passthrough request) is granted exactly; 6 channels clamp to 2;
//       1 kHz rises to the lowest supported rate, 5512 Hz; a sink fixed to
//       S24 (not offered) fails to open with EOPNOTSUPP.  Then, once DHCP
//       is done, it prints "audio-net: listening" (tools/audio_stream.py's
//       start marker) and runs `play --net 5004` to the stream's end; the
//       command's output goes to the console for the case's check, and its
//       status must be 0.
module {
  llvm.mlir.global internal constant @l_play("play --net 5004\00")
  llvm.mlir.global internal constant @m_listen("audio-net: listening\0A\00")
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @serial_out(!llvm.ptr, i64)
  llvm.func @snd_available() -> i1
  llvm.func @net_pairs() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @au_sink_negotiate(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @au_sink_new(i64, i64, i64) -> !llvm.ptr
  llvm.func @au_sink_set_format(!llvm.ptr, i64) -> i64
  llvm.func @au_sink_open(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)

  // au_sink_negotiate(rate, ch, fmt) yields {wr, wc, wf}.
  func.func private @neg(%acc: i64, %rate: i64, %ch: i64, %fmt: i64, %wr: i64, %wc: i64, %wf: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @au_sink_negotiate(%rate, %ch, %fmt, %out) : (i64, i64, i64, !llvm.ptr) -> i64
    %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %gr = llvm.load %out : !llvm.ptr -> i64
    %gc = llvm.load %p1 : !llvm.ptr -> i64
    %gf = llvm.load %p2 : !llvm.ptr -> i64
    %a0 = func.call @t_expect_eq(%acc, %r, %c0, %code) : (i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %gr, %wr, %code) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %gc, %wc, %code) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %gf, %wf, %code) : (i64, i64, i64, i64) -> i64
    return %a3 : i64
  }

  func.func @test_play_net() -> i64 attributes {test.cases = "audio-net", test.timeout_ms = 400000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %r48 = arith.constant 48000 : i64
    %r8 = arith.constant 8000 : i64
    %r1k = arith.constant 1000 : i64
    %r5512 = arith.constant 5512 : i64
    %s16 = arith.constant 5 : i64
    %s24 = arith.constant 15 : i64
    %flt = arith.constant 19 : i64
    %eopnotsupp = arith.constant -95 : i64
    %avail = llvm.call @snd_available() : () -> i1
    %a0 = func.call @t_expect(%c0, %avail, %c1) : (i64, i1, i64) -> i64
    %a1 = func.call @neg(%a0, %r48, %c2, %c0, %r48, %c2, %flt, %c2) : (i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a2 = func.call @neg(%a1, %r8, %c1, %s16, %r8, %c1, %s16, %c3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a3 = func.call @neg(%a2, %r48, %c6, %c0, %r48, %c2, %flt, %c4) : (i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a4 = func.call @neg(%a3, %r1k, %c2, %c0, %r5512, %c2, %flt, %c5) : (i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %period = arith.constant 960 : i64
    %sink = llvm.call @au_sink_new(%r48, %c2, %period) : (i64, i64, i64) -> !llvm.ptr
    %sf = llvm.call @au_sink_set_format(%sink, %s24) : (!llvm.ptr, i64) -> i64
    %so = llvm.call @au_sink_open(%sink) : (!llvm.ptr) -> i64
    %a5 = func.call @t_expect_eq(%a4, %so, %eopnotsupp, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%sink) : (!llvm.ptr) -> ()
    // The network, then the stream.
    %np = llvm.call @net_pairs() : () -> i64
    %hasnet = arith.cmpi ne, %np, %c0 : i64
    %a6 = func.call @t_expect(%a5, %hasnet, %c7) : (i64, i1, i64) -> i64
    %tmo = arith.constant 20000000000 : i64
    %dw = llvm.call @dhcp_wait(%tmo) : (i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %dw, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %a7, %c0 : i64
    cf.cond_br %ok, ^play, ^ret(%a7 : i64)
  ^play:
    %m = llvm.mlir.addressof @m_listen : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %cap = arith.constant 65536 : i64
    %out = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %line = llvm.mlir.addressof @l_play : !llvm.ptr
    %r:2 = func.call @t_sh_capture(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    llvm.call @serial_out(%out, %r#1) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %a8 = func.call @t_expect_eq(%a7, %r#0, %c0, %c8) : (i64, i64, i64, i64) -> i64
    cf.br ^ret(%a8 : i64)
  ^ret(%x: i64):
    return %x : i64
  }
}
