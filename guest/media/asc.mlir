// MPEG-4 Audio AudioSpecificConfig (ISO/IEC 14496-3 section 1.6.2.1) with
// its GASpecificConfig (section 4.4.1) for AAC, as carried by the esds box
// of MP4/M4A files (the `media` shell command, apps/cmd_media.mlir).
//
// asc_parse(buf, len, info) reads, MSB first:
//   audioObjectType (5 bits; 31 escapes to 32 + 6 more bits), which must be
//   a GA type 1..4, 6 or 7 (AAC main/LC/SSR/LTP, scalable, TwinVQ);
//   samplingFrequencyIndex (4 bits) < 13 (table 1.18), or 15 followed by an
//   explicit 24-bit rate; channelConfiguration (4 bits) != 0;
//   GASpecificConfig: frameLengthFlag, dependsOnCoreCoder (then a 14-bit
//   coreCoderDelay), extensionFlag.
// info is 5 x i64:
//   [0] audioObjectType  [1] samplingFrequencyIndex  [2] sample rate (Hz)
//   [3] channelConfiguration  [4] frameLengthFlag (1: 960-sample frames)
// Returns 5, or -1 for a short buffer or an unsupported/invalid value.
// O(1) time and space.
module {
  llvm.mlir.global internal constant @as_rates(dense<[96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350]> : tensor<13xi64>) : !llvm.array<13 x i64>

  // n bits (n <= 24) at bit position pos: (value, pos + n), value -1 when
  // they run past len bytes.
  func.func private @bits(%buf: !llvm.ptr, %len: i64, %pos: i64, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %end = arith.addi %pos, %n : i64
    %lenbits = arith.muli %len, %c8 : i64
    %fits = arith.cmpi ule, %end, %lenbits : i64
    %v = scf.if %fits -> (i64) {
      %r = scf.for %i = %pos to %end step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %byte = arith.shrui %i, %c3 : i64
        %bp = llvm.getelementptr %buf[%byte] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b8 = llvm.load %bp : !llvm.ptr -> i8
        %b = arith.extui %b8 : i8 to i64
        %in = arith.andi %i, %c7 : i64
        %sh = arith.subi %c7, %in : i64
        %bit0 = arith.shrui %b, %sh : i64
        %bit = arith.andi %bit0, %c1 : i64
        %a2 = arith.shli %acc, %c1 : i64
        %a3 = arith.ori %a2, %bit : i64
        scf.yield %a3 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %v, %end : i64, i64
  }

  func.func @asc_parse(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c24 = arith.constant 24 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %cm1 = arith.constant -1 : i64
    %t0:2 = func.call @bits(%buf, %len, %c0, %c5) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %esc = arith.cmpi eq, %t0#0, %c31 : i64
    %t1:2 = scf.if %esc -> (i64, i64) {
      %x:2 = func.call @bits(%buf, %len, %t0#1, %c6) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %bad = arith.cmpi slt, %x#0, %c0 : i64
      %v0 = arith.addi %x#0, %c32 : i64
      %v = arith.select %bad, %cm1, %v0 : i64
      scf.yield %v, %x#1 : i64, i64
    } else {
      scf.yield %t0#0, %t0#1 : i64, i64
    }
    %aot = arith.addi %t1#0, %c0 : i64
    %f:2 = func.call @bits(%buf, %len, %t1#1, %c4) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %explicit = arith.cmpi eq, %f#0, %c15 : i64
    %r:2 = scf.if %explicit -> (i64, i64) {
      %x:2 = func.call @bits(%buf, %len, %f#1, %c24) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      %inr = arith.cmpi ult, %f#0, %c13 : i64
      %fi = arith.select %inr, %f#0, %c0 : i64
      %tab = llvm.mlir.addressof @as_rates : !llvm.ptr
      %rp = llvm.getelementptr %tab[%fi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rv = llvm.load %rp : !llvm.ptr -> i64
      %rate = arith.select %inr, %rv, %cm1 : i64
      scf.yield %rate, %f#1 : i64, i64
    }
    %ch:2 = func.call @bits(%buf, %len, %r#1, %c4) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    // GASpecificConfig.
    %fl:2 = func.call @bits(%buf, %len, %ch#1, %c1) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %core:2 = func.call @bits(%buf, %len, %fl#1, %c1) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %hascore = arith.cmpi eq, %core#0, %c1 : i64
    %delay = arith.select %hascore, %c14, %c0 : i64
    %d:2 = func.call @bits(%buf, %len, %core#1, %delay) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %ext:2 = func.call @bits(%buf, %len, %d#1, %c1) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    // Accepted object types: 1-4, 6, 7.
    %a1 = arith.cmpi uge, %aot, %c1 : i64
    %a4 = arith.cmpi ule, %aot, %c4 : i64
    %a14 = arith.andi %a1, %a4 : i1
    %a6 = arith.cmpi eq, %aot, %c6 : i64
    %a7 = arith.cmpi eq, %aot, %c7 : i64
    %a67 = arith.ori %a6, %a7 : i1
    %aok = arith.ori %a14, %a67 : i1
    %rok = arith.cmpi sgt, %r#0, %c0 : i64
    %cok = arith.cmpi sgt, %ch#0, %c0 : i64
    %eok = arith.cmpi sge, %ext#0, %c0 : i64
    %dok = arith.cmpi sge, %d#0, %c0 : i64
    %k1 = arith.andi %aok, %rok : i1
    %k2 = arith.andi %k1, %cok : i1
    %k3 = arith.andi %k2, %eok : i1
    %ok = arith.andi %k3, %dok : i1
    cf.cond_br %ok, ^store, ^bad
  ^store:
    %p1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %info[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %aot, %info : i64, !llvm.ptr
    llvm.store %f#0, %p1 : i64, !llvm.ptr
    llvm.store %r#0, %p2 : i64, !llvm.ptr
    llvm.store %ch#0, %p3 : i64, !llvm.ptr
    llvm.store %fl#0, %p4 : i64, !llvm.ptr
    return %c5 : i64
  ^bad:
    return %cm1 : i64
  }
}
