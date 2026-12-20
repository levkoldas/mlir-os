// media/codec/miditrk: walk of a track with note on, running-status note
// off and end-of-track meta (3 events, 480 ticks), and rejection of a track
// whose only content is a delta-time.  Returns 0 or the number of the first
// failed check.
// test_miditrk_sysex: a SysEx event (F0, VLQ length 3, data ending F7)
// before a note on and end-of-track parses as 3 events (SysEx used to be
// read as two data bytes, misparsing the rest); a data byte right after a
// meta event (running status cancelled) and a 5-byte delta-time are
// malformed.
module {
  llvm.func @midi_parse_track(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @mt_track("MTrk\00\00\00\0D\00\90<@\00\80<\00\83`\FF/\00")
  llvm.mlir.global internal constant @mt_expect(dense<[3, 255, 480]> : tensor<3xi64>) : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @mt_sysex("MTrk\00\00\00\0E\00\F0\03\01\02\F7\00\90<@\00\FF/\00")
  llvm.mlir.global internal constant @mt_sysex_expect(dense<[3, 255, 0]> : tensor<3xi64>) : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @mt_metarun("MTrk\00\00\00\0B\00\90<@\00\FF\01\00\00<\00")
  llvm.mlir.global internal constant @mt_vlq5("MTrk\00\00\00\08\81\81\81\81\00\90<@")
  llvm.mlir.global internal constant @mt_deltonly("MTrk\00\00\00\01\00")

  func.func @test_miditrk() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %c21 = arith.constant 21 : i64
    %c24 = arith.constant 24 : i64
    %m1 = arith.constant -1 : i64
    %one = arith.constant 1 : i32
    %track = llvm.mlir.addressof @mt_track : !llvm.ptr
    %want = llvm.mlir.addressof @mt_expect : !llvm.ptr
    %delt = llvm.mlir.addressof @mt_deltonly : !llvm.ptr
    %out = llvm.alloca %one x !llvm.array<3 x i64> : (i32) -> !llvm.ptr
    %n = llvm.call @midi_parse_track(%track, %c21, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %n, %c3, %c1) : (i64, i64, i64, i64) -> i64
    %ok = func.call @t_memeq(%out, %want, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %ok, %c2) : (i64, i1, i64) -> i64
    %nd = llvm.call @midi_parse_track(%delt, %c9, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r3 = func.call @t_expect_eq(%r2, %nd, %m1, %c3) : (i64, i64, i64, i64) -> i64
    return %r3 : i64
  }

  func.func @test_miditrk_sysex() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c19 = arith.constant 19 : i64
    %c22 = arith.constant 22 : i64
    %c24 = arith.constant 24 : i64
    %m1 = arith.constant -1 : i64
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %sx = llvm.mlir.addressof @mt_sysex : !llvm.ptr
    %want = llvm.mlir.addressof @mt_sysex_expect : !llvm.ptr
    %n1 = llvm.call @midi_parse_track(%sx, %c22, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %n1, %c3, %c1) : (i64, i64, i64, i64) -> i64
    %ok = func.call @t_memeq(%out, %want, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %ok, %c2) : (i64, i1, i64) -> i64
    %mr = llvm.mlir.addressof @mt_metarun : !llvm.ptr
    %n2 = llvm.call @midi_parse_track(%mr, %c19, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r3 = func.call @t_expect_eq(%r2, %n2, %m1, %c3) : (i64, i64, i64, i64) -> i64
    %v5 = llvm.mlir.addressof @mt_vlq5 : !llvm.ptr
    %n3 = llvm.call @midi_parse_track(%v5, %c16, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r4 = func.call @t_expect_eq(%r3, %n3, %m1, %c4) : (i64, i64, i64, i64) -> i64
    return %r4 : i64
  }
}
