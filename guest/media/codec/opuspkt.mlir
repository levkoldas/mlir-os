// Opus packet framing (RFC 6716 section 3): the TOC byte and the frame
// packing of codes 0-3, with the section 3.4 conformance rules.
//
// opuspkt_parse(pkt, len, out[10]) -> 10 | -1
//   Needs len > 0.  Stores
//     out = {config, mode (0 SILK, 1 hybrid, 2 CELT), bandwidth (0 NB,
//            1 MB, 2 WB, 3 SWB, 4 FB), frame duration in 0.5 ms units,
//            stereo flag, frame-count code, frame count, packet duration in
//            0.5 ms units, offset of the first frame, first frame's
//            length}.
//   Code 0: one frame of len - 1 bytes.  Code 1: two equal frames (len - 1
//   even).  Code 2: two frames, the first's length coded (section 3.2.1:
//   one byte below 252, else b0 + 4 b1), which must fit.  Code 3: a count
//   byte with 1..48 frames and at most 120 ms in total, then with the
//   padding flag the padding length (section 3.2.5: a chain of bytes, 255
//   adding 254 and continuing) whose padding must fit at the packet's end;
//   VBR: M - 1 coded frame lengths, the last frame the rest before the
//   padding; CBR: the bytes before the padding split into M equal frames.
//   Every frame is at most 1275 bytes (R2).  -1 on any violation.
// Algorithm: TOC table decode, then the length and padding fields; O(M +
// padding chain).
module {
  // Section 3.2.1 frame length at buf[i] (one byte < 252, else
  // b0 + 4 * b1), bounded by n.  Returns (length, index after it), or
  // (-1, i) when the bytes run past n.
  func.func private @frame_len(%buf: !llvm.ptr, %i: i64, %n: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c252 = arith.constant 252 : i64
    %cm1 = arith.constant -1 : i64
    %in = arith.cmpi ult, %i, %n : i64
    %len, %next = scf.if %in -> (i64, i64) {
      %p0 = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v0 = llvm.load %p0 : !llvm.ptr -> i8
      %b0 = arith.extui %v0 : i8 to i64
      %i1 = arith.addi %i, %c1 : i64
      %short = arith.cmpi ult, %b0, %c252 : i64
      %l, %nx = scf.if %short -> (i64, i64) {
        scf.yield %b0, %i1 : i64, i64
      } else {
        %in1 = arith.cmpi ult, %i1, %n : i64
        %l2, %nx2 = scf.if %in1 -> (i64, i64) {
          %p1 = llvm.getelementptr %buf[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v1 = llvm.load %p1 : !llvm.ptr -> i8
          %b1 = arith.extui %v1 : i8 to i64
          %hi = arith.shli %b1, %c2 : i64
          %sum = arith.ori %b0, %hi : i64
          %i2 = arith.addi %i, %c2 : i64
          scf.yield %sum, %i2 : i64, i64
        } else {
          scf.yield %cm1, %i : i64, i64
        }
        scf.yield %l2, %nx2 : i64, i64
      }
      scf.yield %l, %nx : i64, i64
    } else {
      scf.yield %cm1, %i : i64, i64
    }
    return %len, %next : i64, i64
  }

  func.func @opuspkt_parse(%pkt: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %c40 = arith.constant 40 : i64
    %c63 = arith.constant 63 : i64
    %c80 = arith.constant 80 : i64
    %c120 = arith.constant 120 : i64
    %c240 = arith.constant 240 : i64
    %c254 = arith.constant 254 : i64
    %c255 = arith.constant 255 : i64
    %c1275 = arith.constant 1275 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %nonempty = arith.cmpi ugt, %len, %c0 : i64
    %r = scf.if %nonempty -> (i64) {
      %tv = llvm.load %pkt : !llvm.ptr -> i8
      %toc = arith.extui %tv : i8 to i64
      %config = arith.shrui %toc, %c3 : i64
      %ssh = arith.shrui %toc, %c2 : i64
      %stereo = arith.andi %ssh, %c1 : i64
      %code = arith.andi %toc, %c3 : i64
      // Table 2: config 0-11 SILK (NB, MB, WB x4), 12-15 hybrid (SWB, FB
      // x2), 16-31 CELT (NB, WB, SWB, FB x4).
      %lt4 = arith.cmpi ult, %config, %c4 : i64
      %lt8 = arith.cmpi ult, %config, %c8 : i64
      %lt12 = arith.cmpi ult, %config, %c12 : i64
      %lt14 = arith.cmpi ult, %config, %c14 : i64
      %lt16 = arith.cmpi ult, %config, %c16 : i64
      %lt20 = arith.cmpi ult, %config, %c20 : i64
      %lt24 = arith.cmpi ult, %config, %c24 : i64
      %lt28 = arith.cmpi ult, %config, %c28 : i64
      %m_h = arith.select %lt16, %c1, %c2 : i64
      %mode = arith.select %lt12, %c0, %m_h : i64
      %bw8 = arith.select %lt28, %c3, %c4 : i64
      %bw7 = arith.select %lt24, %c2, %bw8 : i64
      %bw6 = arith.select %lt20, %c0, %bw7 : i64
      %bw5 = arith.select %lt16, %c4, %bw6 : i64
      %bw4 = arith.select %lt14, %c3, %bw5 : i64
      %bw3 = arith.select %lt12, %c2, %bw4 : i64
      %bw2 = arith.select %lt8, %c1, %bw3 : i64
      %bw = arith.select %lt4, %c0, %bw2 : i64
      // Frame size in 0.5 ms units from config & 3: SILK 10/20/40/60 ms,
      // hybrid 10/20 ms, CELT 2.5/5/10/20 ms.
      %k = arith.andi %config, %c3 : i64
      %k0 = arith.cmpi eq, %k, %c0 : i64
      %k2 = arith.cmpi eq, %k, %c2 : i64
      %klo = arith.cmpi ult, %k, %c2 : i64
      %s_lo = arith.select %k0, %c20, %c40 : i64
      %s_hi = arith.select %k2, %c80, %c120 : i64
      %silk = arith.select %klo, %s_lo, %s_hi : i64
      %kodd = arith.andi %k, %c1 : i64
      %keven = arith.cmpi eq, %kodd, %c0 : i64
      %hybrid = arith.select %keven, %c20, %c40 : i64
      %e_lo = arith.select %k0, %c5, %c10 : i64
      %e_hi = arith.select %k2, %c20, %c40 : i64
      %celt = arith.select %klo, %e_lo, %e_hi : i64
      %is_silk = arith.cmpi eq, %mode, %c0 : i64
      %is_celt = arith.cmpi eq, %mode, %c2 : i64
      %d_sh = arith.select %is_silk, %silk, %hybrid : i64
      %dur = arith.select %is_celt, %celt, %d_sh : i64
      %body = arith.subi %len, %c1 : i64
      %code0 = arith.cmpi eq, %code, %c0 : i64
      %code1 = arith.cmpi eq, %code, %c1 : i64
      %code2 = arith.cmpi eq, %code, %c2 : i64
      %dur2 = arith.muli %dur, %c2 : i64
      %ok, %count, %total, %off, %flen = scf.if %code0 -> (i1, i64, i64, i64, i64) {
        %c0ok = arith.cmpi ule, %body, %c1275 : i64
        scf.yield %c0ok, %c1, %dur, %c1, %body : i1, i64, i64, i64, i64
      } else {
        %a, %b, %c, %d, %e = scf.if %code1 -> (i1, i64, i64, i64, i64) {
          // R3: two frames of equal size.
          %odd = arith.andi %body, %c1 : i64
          %even = arith.cmpi eq, %odd, %c0 : i64
          %half = arith.divui %body, %c2 : i64
          %hok = arith.cmpi ule, %half, %c1275 : i64
          %c1ok = arith.andi %even, %hok : i1
          scf.yield %c1ok, %c2, %dur2, %c1, %half : i1, i64, i64, i64, i64
        } else {
          %a2, %b2, %c2r, %d2, %e2 = scf.if %code2 -> (i1, i64, i64, i64, i64) {
            // R4: the first frame's length, the second frame the rest.
            %l1, %pos = func.call @frame_len(%pkt, %c1, %len) : (!llvm.ptr, i64, i64) -> (i64, i64)
            %valid = arith.cmpi sge, %l1, %c0 : i64
            %room = arith.subi %len, %pos : i64
            %fits = arith.cmpi ule, %l1, %room : i64
            %second = arith.subi %room, %l1 : i64
            %s2ok = arith.cmpi ule, %second, %c1275 : i64
            %ok2a = arith.andi %valid, %fits : i1
            %ok2 = arith.andi %ok2a, %s2ok : i1
            scf.yield %ok2, %c2, %dur2, %pos, %l1 : i1, i64, i64, i64, i64
          } else {
            // Code 3: frame count byte.
            %two = arith.cmpi uge, %len, %c2 : i64
            %a3, %b3, %c3r, %d3, %e3 = scf.if %two -> (i1, i64, i64, i64, i64) {
              %pc = llvm.getelementptr %pkt[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %cv = llvm.load %pc : !llvm.ptr -> i8
              %cb = arith.extui %cv : i8 to i64
              %m = arith.andi %cb, %c63 : i64
              %psh = arith.shrui %cb, %c6 : i64
              %padded = arith.andi %psh, %c1 : i64
              %vsh = arith.shrui %cb, %c7 : i64
              %vbr = arith.andi %vsh, %c1 : i64
              %some = arith.cmpi ugt, %m, %c0 : i64
              %tot = arith.muli %dur, %m : i64
              %le120 = arith.cmpi ule, %tot, %c240 : i64
              %count_ok = arith.andi %some, %le120 : i1
              // R7 padding: length bytes from offset 2, each 255 adding
              // 254 and continuing; (bytes in the chain ended, next
              // offset, padding bytes).
              %has_pad = arith.cmpi eq, %padded, %c1 : i64
              %more0 = arith.extui %has_pad : i1 to i64
              %pw:3 = scf.while (%i = %c2, %pad = %c0, %more = %more0) : (i64, i64, i64) -> (i64, i64, i64) {
                %again = arith.cmpi ne, %more, %c0 : i64
                %inb = arith.cmpi ult, %i, %len : i64
                %go = arith.andi %again, %inb : i1
                scf.condition(%go) %i, %pad, %more : i64, i64, i64
              } do {
              ^bb0(%i: i64, %pad: i64, %more: i64):
                %bp = llvm.getelementptr %pkt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %bv = llvm.load %bp : !llvm.ptr -> i8
                %pbv = arith.extui %bv : i8 to i64
                %cont = arith.cmpi eq, %pbv, %c255 : i64
                %add = arith.select %cont, %c254, %pbv : i64
                %np = arith.addi %pad, %add : i64
                %i1 = arith.addi %i, %c1 : i64
                %nm = arith.extui %cont : i1 to i64
                scf.yield %i1, %np, %nm : i64, i64, i64
              }
              %chain_end = arith.cmpi eq, %pw#2, %c0 : i64
              %pos1 = arith.addi %pw#0, %c0 : i64
              %left1 = arith.subi %len, %pos1 : i64
              %pad_fits = arith.cmpi ule, %pw#1, %left1 : i64
              %pad_ok = arith.andi %chain_end, %pad_fits : i1
              %is_vbr = arith.cmpi eq, %vbr, %c1 : i64
              // VBR (R6): M - 1 frame lengths, the last frame the rest;
              // CBR (R5): M frames of equal size.  (ok, data offset,
              // first frame length)
              %fk, %fpos, %ffirst = scf.if %is_vbr -> (i1, i64, i64) {
                %m1 = arith.subi %m, %c1 : i64
                %vw:5 = scf.while (%vk = %c0, %p = %pos1, %sum = %c0, %first = %c0, %vok = %pad_ok) : (i64, i64, i64, i64, i1) -> (i64, i64, i64, i64, i1) {
                  %mk = arith.cmpi ult, %vk, %m1 : i64
                  %g = arith.andi %mk, %vok : i1
                  scf.condition(%g) %vk, %p, %sum, %first, %vok : i64, i64, i64, i64, i1
                } do {
                ^bb0(%vk: i64, %p: i64, %sum: i64, %first: i64, %vok: i1):
                  %fl, %fn = func.call @frame_len(%pkt, %p, %len) : (!llvm.ptr, i64, i64) -> (i64, i64)
                  %fv = arith.cmpi sge, %fl, %c0 : i64
                  %vk0 = arith.cmpi eq, %vk, %c0 : i64
                  %nf = arith.select %vk0, %fl, %first : i64
                  %ns = arith.addi %sum, %fl : i64
                  %vk1 = arith.addi %vk, %c1 : i64
                  scf.yield %vk1, %fn, %ns, %nf, %fv : i64, i64, i64, i64, i1
                }
                %rest0 = arith.subi %len, %vw#1 : i64
                %rest1 = arith.subi %rest0, %pw#1 : i64
                %last = arith.subi %rest1, %vw#2 : i64
                %lpos = arith.cmpi sge, %last, %c0 : i64
                %lmax = arith.cmpi sle, %last, %c1275 : i64
                %l0 = arith.andi %vw#4, %lpos : i1
                %lok = arith.andi %l0, %lmax : i1
                %only = arith.cmpi eq, %m, %c1 : i64
                %vfirst = arith.select %only, %last, %vw#3 : i64
                scf.yield %lok, %vw#1, %vfirst : i1, i64, i64
              } else {
                %data = arith.subi %left1, %pw#1 : i64
                %m1c = arith.maxui %m, %c1 : i64
                %fsz = arith.divui %data, %m1c : i64
                %crem = arith.remui %data, %m1c : i64
                %whole = arith.cmpi eq, %crem, %c0 : i64
                %fmax = arith.cmpi ule, %fsz, %c1275 : i64
                %c0a = arith.andi %pad_ok, %whole : i1
                %cok = arith.andi %c0a, %fmax : i1
                scf.yield %cok, %pos1, %fsz : i1, i64, i64
              }
              %ok_cp = arith.andi %count_ok, %fk : i1
              scf.yield %ok_cp, %m, %tot, %fpos, %ffirst : i1, i64, i64, i64, i64
            } else {
              scf.yield %false, %c0, %c0, %c0, %c0 : i1, i64, i64, i64, i64
            }
            scf.yield %a3, %b3, %c3r, %d3, %e3 : i1, i64, i64, i64, i64
          }
          scf.yield %a2, %b2, %c2r, %d2, %e2 : i1, i64, i64, i64, i64
        }
        scf.yield %a, %b, %c, %d, %e : i1, i64, i64, i64, i64
      }
      %res = scf.if %ok -> (i64) {
        %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o4 = llvm.getelementptr %out[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o5 = llvm.getelementptr %out[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o6 = llvm.getelementptr %out[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o7 = llvm.getelementptr %out[%c7] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o8 = llvm.getelementptr %out[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o9 = llvm.getelementptr %out[%c9] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %config, %out : i64, !llvm.ptr
        llvm.store %mode, %o1 : i64, !llvm.ptr
        llvm.store %bw, %o2 : i64, !llvm.ptr
        llvm.store %dur, %o3 : i64, !llvm.ptr
        llvm.store %stereo, %o4 : i64, !llvm.ptr
        llvm.store %code, %o5 : i64, !llvm.ptr
        llvm.store %count, %o6 : i64, !llvm.ptr
        llvm.store %total, %o7 : i64, !llvm.ptr
        llvm.store %off, %o8 : i64, !llvm.ptr
        llvm.store %flen, %o9 : i64, !llvm.ptr
        scf.yield %c10 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }
}
