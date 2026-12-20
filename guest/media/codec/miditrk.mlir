// Standard MIDI File track chunk walk (MMA "Standard MIDI Files 1.0", 1996:
// "MTrk" <big-endian length> then <delta-time VLQ> <event> pairs, with
// running status).
//
// midi_parse_track(buf, len, info) needs len >= 8, the "MTrk" tag and the
// chunk inside buf.  Each event is a delta-time (variable-length quantity,
// 7 bits per byte, MSB first, continuation in bit 7, at most 4 bytes)
// followed by one of
//   0xFF meta: type byte, VLQ length, data;
//   0xF0 / 0xF7 SysEx: VLQ length, data;
//   a channel message (0x80-0xEF) with its status byte or running status:
//   1 data byte for 0xCn/0xDn, else 2.
// Meta and SysEx events cancel running status, so a data byte after one
// (or before any channel message) is malformed, as are the system common
// and real-time bytes 0xF1-0xF6 and 0xF8-0xFE (not file events).  Every
// event must lie inside the chunk.  info is 3 x i64:
//   [0] number of events  [1] status byte of the last event (0 if none)
//   [2] sum of delta-times (track length in ticks)
// Returns 3, or -1.
//
// O(chunk length) time, O(1) space.
module {
  llvm.mlir.global internal constant @mt_magic("MTrk")
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @be32_ld(!llvm.ptr) -> i64

  // VLQ at buf[pos..end): (value, position after it), or (-1, _) when it
  // does not end before end or within 4 bytes.
  func.func private @vlq(%buf: !llvm.ptr, %pos: i64, %end: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %m1 = arith.constant -1 : i64
    %lim0 = arith.addi %pos, %c4 : i64
    %lim = arith.minui %lim0, %end : i64
    %w:3 = scf.while (%p = %pos, %acc = %c0, %st = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %go = arith.cmpi eq, %st, %c0 : i64
      scf.condition(%go) %p, %acc, %st : i64, i64, i64
    } do {
    ^bb0(%p: i64, %acc: i64, %st: i64):
      %in = arith.cmpi ult, %p, %lim : i64
      %n:3 = scf.if %in -> (i64, i64, i64) {
        %bp = llvm.getelementptr %buf[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b8 = llvm.load %bp : !llvm.ptr -> i8
        %b = arith.extui %b8 : i8 to i64
        %sh = arith.shli %acc, %c7 : i64
        %lo = arith.andi %b, %c127 : i64
        %na = arith.ori %sh, %lo : i64
        %np = arith.addi %p, %c1 : i64
        %cb = arith.andi %b, %c128 : i64
        %more = arith.cmpi ne, %cb, %c0 : i64
        %ns = arith.select %more, %c0, %c1 : i64
        scf.yield %np, %na, %ns : i64, i64, i64
      } else {
        scf.yield %p, %acc, %c2 : i64, i64, i64
      }
      scf.yield %n#0, %n#1, %n#2 : i64, i64, i64
    }
    %ok = arith.cmpi eq, %w#2, %c1 : i64
    %v = arith.select %ok, %w#1, %m1 : i64
    return %v, %w#0 : i64, i64
  }

  func.func @midi_parse_track(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %c208 = arith.constant 208 : i64
    %c240 = arith.constant 240 : i64
    %c247 = arith.constant 247 : i64
    %c255 = arith.constant 255 : i64
    %true = arith.constant true
    %m1 = arith.constant -1 : i64
    %z = arith.constant 0 : i32
    %big = arith.cmpi uge, %len, %c8 : i64
    %r = scf.if %big -> (i64) {
      %tag = llvm.mlir.addressof @mt_magic : !llvm.ptr
      %d = llvm.call @memcmp(%buf, %tag, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %tok = arith.cmpi eq, %d, %z : i32
      %lp = llvm.getelementptr %buf[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %clen = func.call @be32_ld(%lp) : (!llvm.ptr) -> i64
      %end = arith.addi %clen, %c8 : i64
      %fits = arith.cmpi ule, %end, %len : i64
      %ok = arith.andi %tok, %fits : i1
      %rr = scf.if %ok -> (i64) {
        // st: 0 walking, 1 chunk consumed, 2 malformed; run is the
        // running status, last the status of the last event.
        %w:6 = scf.while (%pos = %c8, %events = %c0, %ticks = %c0, %run = %c0, %last = %c0, %st = %c0) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64) {
          %go = arith.cmpi eq, %st, %c0 : i64
          scf.condition(%go) %pos, %events, %ticks, %run, %last, %st : i64, i64, i64, i64, i64, i64
        } do {
        ^bb0(%pos: i64, %events: i64, %ticks: i64, %run: i64, %last: i64, %st: i64):
          %more = arith.cmpi ult, %pos, %end : i64
          %step:6 = scf.if %more -> (i64, i64, i64, i64, i64, i64) {
            %delta, %ep = func.call @vlq(%buf, %pos, %end) : (!llvm.ptr, i64, i64) -> (i64, i64)
            %dok = arith.cmpi sge, %delta, %c0 : i64
            %ein = arith.cmpi ult, %ep, %end : i64
            %hok = arith.andi %dok, %ein : i1
            %h:6 = scf.if %hok -> (i64, i64, i64, i64, i64, i64) {
              %sp = llvm.getelementptr %buf[%ep] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %s8 = llvm.load %sp : !llvm.ptr -> i8
              %sb = arith.extui %s8 : i8 to i64
              %data = arith.cmpi ult, %sb, %c128 : i64
              %norun = arith.cmpi eq, %run, %c0 : i64
              %ep1 = arith.addi %ep, %c1 : i64
              %q = arith.select %data, %ep, %ep1 : i64
              %status = arith.select %data, %run, %sb : i64
              %badrun = arith.andi %data, %norun : i1
              %meta = arith.cmpi eq, %status, %c255 : i64
              %sx0 = arith.cmpi eq, %status, %c240 : i64
              %sx1 = arith.cmpi eq, %status, %c247 : i64
              %sysex = arith.ori %sx0, %sx1 : i1
              %sys = arith.cmpi uge, %status, %c240 : i64
              %ms = arith.ori %meta, %sysex : i1
              %nms = arith.xori %ms, %true : i1
              %badsys = arith.andi %sys, %nms : i1
              %reject = arith.ori %badrun, %badsys : i1
              %next = scf.if %reject -> (i64) {
                scf.yield %m1 : i64
              } else {
                %nx = scf.if %ms -> (i64) {
                  // Meta: a type byte first; then both: VLQ length, data.
                  %skip = arith.select %meta, %c1, %c0 : i64
                  %vlp = arith.addi %q, %skip : i64
                  %qin = arith.cmpi ule, %vlp, %end : i64
                  %mr = scf.if %qin -> (i64) {
                    %mlen, %mp = func.call @vlq(%buf, %vlp, %end) : (!llvm.ptr, i64, i64) -> (i64, i64)
                    %lok = arith.cmpi sge, %mlen, %c0 : i64
                    %room = arith.subi %end, %mp : i64
                    %mfit = arith.cmpi ule, %mlen, %room : i64
                    %mok = arith.andi %lok, %mfit : i1
                    %mend = arith.addi %mp, %mlen : i64
                    %mv = arith.select %mok, %mend, %m1 : i64
                    scf.yield %mv : i64
                  } else {
                    scf.yield %m1 : i64
                  }
                  scf.yield %mr : i64
                } else {
                  %hi = arith.andi %status, %c240 : i64
                  %pc = arith.cmpi eq, %hi, %c192 : i64
                  %cp = arith.cmpi eq, %hi, %c208 : i64
                  %one = arith.ori %pc, %cp : i1
                  %n = arith.select %one, %c1, %c2 : i64
                  %cend = arith.addi %q, %n : i64
                  %cfit = arith.cmpi ule, %cend, %end : i64
                  %cv = arith.select %cfit, %cend, %m1 : i64
                  scf.yield %cv : i64
                }
                scf.yield %nx : i64
              }
              // Meta and SysEx events cancel running status.
              %nrun = arith.select %ms, %c0, %status : i64
              %bad = arith.cmpi eq, %next, %m1 : i64
              %ne = arith.addi %events, %c1 : i64
              %nt = arith.addi %ticks, %delta : i64
              %nst = arith.select %bad, %c2, %c0 : i64
              scf.yield %next, %ne, %nt, %nrun, %status, %nst : i64, i64, i64, i64, i64, i64
            } else {
              scf.yield %pos, %events, %ticks, %run, %last, %c2 : i64, i64, i64, i64, i64, i64
            }
            scf.yield %h#0, %h#1, %h#2, %h#3, %h#4, %h#5 : i64, i64, i64, i64, i64, i64
          } else {
            scf.yield %pos, %events, %ticks, %run, %last, %c1 : i64, i64, i64, i64, i64, i64
          }
          scf.yield %step#0, %step#1, %step#2, %step#3, %step#4, %step#5 : i64, i64, i64, i64, i64, i64
        }
        %done = arith.cmpi eq, %w#5, %c1 : i64
        %res = scf.if %done -> (i64) {
          %i0 = llvm.getelementptr %info[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %w#1, %i0 : i64, !llvm.ptr
          %i1 = llvm.getelementptr %info[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %w#4, %i1 : i64, !llvm.ptr
          %i2 = llvm.getelementptr %info[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %w#2, %i2 : i64, !llvm.ptr
          scf.yield %c3 : i64
        } else {
          scf.yield %m1 : i64
        }
        scf.yield %res : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }
}
