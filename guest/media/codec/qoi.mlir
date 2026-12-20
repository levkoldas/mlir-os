// QOI ("Quite OK Image", qoiformat.org specification 1.0, 2022) decoder.
//
// qoi_decode(buf, len, out, cap) -> n
//   buf holds a 14-byte header ("qoif", big-endian u32 width and height,
//   channels, colorspace) followed by the chunk stream.  Width and height must
//   be nonzero and width*height <= cap.  Decodes width*height pixels into
//   out as RGBA byte quadruples and returns the pixel count, or -1 for a short
//   header, wrong magic, bad dimensions, or a chunk running past len.  The
//   8-byte end marker is not required.  Channels/colorspace are ignored.
//
// Algorithm: the spec's single pass over the chunks with the running pixel
// (initially 0,0,0,255), a 64-entry RGBA index hashed by
// (3r + 5g + 7b + 11a) mod 64, and a run counter.  Chunks: 0xFF RGBA,
// 0xFE RGB, 00xxxxxx INDEX, 01xxxxxx DIFF, 10xxxxxx LUMA (2 bytes),
// 11xxxxxx RUN (length = low bits + 1).  O(len + width*height) time,
// O(1) space (256-byte index on the stack).
module {
  llvm.mlir.global internal constant @magic("qoif")
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @be32_ld(!llvm.ptr) -> i64

  func.func @qoi_decode(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c254 = arith.constant 254 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %m1 = arith.constant -1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %one = arith.constant 1 : i32
    %z8 = arith.constant 0 : i8
    // index[h*4 + c], c = 0..3 for r, g, b, a.
    %index = llvm.alloca %one x !llvm.array<256 x i8> : (i32) -> !llvm.ptr
    %zi = llvm.call @memset(%index, %z8, %c256) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %long = arith.cmpi uge, %len, %c14 : i64
    %r = scf.if %long -> i64 {
      %mg = llvm.mlir.addressof @magic : !llvm.ptr
      %d = llvm.call @memcmp(%buf, %mg, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %magic_ok = arith.cmpi eq, %d, %z32 : i32
      %rm = scf.if %magic_ok -> i64 {
        %pw = llvm.getelementptr %buf[4] : (!llvm.ptr) -> !llvm.ptr, i8
        %ph = llvm.getelementptr %buf[8] : (!llvm.ptr) -> !llvm.ptr, i8
        %w = func.call @be32_ld(%pw) : (!llvm.ptr) -> i64
        %h = func.call @be32_ld(%ph) : (!llvm.ptr) -> i64
        %n = arith.muli %w, %h : i64
        %wnz = arith.cmpi ugt, %w, %c0 : i64
        %hnz = arith.cmpi ugt, %h, %c0 : i64
        %nle = arith.cmpi ule, %n, %cap : i64
        %d0 = arith.andi %wnz, %hnz : i1
        %dims = arith.andi %d0, %nle : i1
        %rd = scf.if %dims -> i64 {
          // State: chunk position, pixel number, pixel r g b a, pending run,
          // failure flag.
          %st:8 = scf.while (%pos = %c14, %i = %c0, %pr = %c0, %pg = %c0, %pb = %c0, %pa = %c255, %run = %c0, %bad = %false)
              : (i64, i64, i64, i64, i64, i64, i64, i1) -> (i64, i64, i64, i64, i64, i64, i64, i1) {
            %more = arith.cmpi ult, %i, %n : i64
            %nbad = arith.xori %bad, %true : i1
            %go = arith.andi %more, %nbad : i1
            scf.condition(%go) %pos, %i, %pr, %pg, %pb, %pa, %run, %bad : i64, i64, i64, i64, i64, i64, i64, i1
          } do {
          ^bb0(%pos: i64, %i: i64, %pr: i64, %pg: i64, %pb: i64, %pa: i64, %run: i64, %bad: i1):
            %inrun = arith.cmpi ugt, %run, %c0 : i64
            %nx:7 = scf.if %inrun -> (i64, i64, i64, i64, i64, i64, i1) {
              %rn = arith.subi %run, %c1 : i64
              scf.yield %pr, %pg, %pb, %pa, %pos, %rn, %false : i64, i64, i64, i64, i64, i64, i1
            } else {
              %avail = arith.cmpi ult, %pos, %len : i64
              %rc:7 = scf.if %avail -> (i64, i64, i64, i64, i64, i64, i1) {
                %p = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %b8 = llvm.load %p : !llvm.ptr -> i8
                %b = arith.extui %b8 : i8 to i64
                %rest = arith.subi %len, %pos : i64
                %tag = arith.shrui %b, %c6 : i64
                %isrgba = arith.cmpi eq, %b, %c255 : i64
                %isrgb = arith.cmpi eq, %b, %c254 : i64
                %isluma = arith.cmpi eq, %tag, %c2 : i64
                %s0 = arith.select %isluma, %c2, %c1 : i64
                %s1 = arith.select %isrgb, %c4, %s0 : i64
                %size = arith.select %isrgba, %c5, %s1 : i64
                %fits = arith.cmpi ule, %size, %rest : i64
                %rf:7 = scf.if %fits -> (i64, i64, i64, i64, i64, i64, i1) {
                  %npos = arith.addi %pos, %size : i64
                  %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i8
                  %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i8
                  %p3 = llvm.getelementptr %p[3] : (!llvm.ptr) -> !llvm.ptr, i8
                  %p4 = llvm.getelementptr %p[4] : (!llvm.ptr) -> !llvm.ptr, i8
                  %ro:5 = scf.if %isrgba -> (i64, i64, i64, i64, i64) {
                    %x1 = llvm.load %p1 : !llvm.ptr -> i8
                    %x2 = llvm.load %p2 : !llvm.ptr -> i8
                    %x3 = llvm.load %p3 : !llvm.ptr -> i8
                    %x4 = llvm.load %p4 : !llvm.ptr -> i8
                    %y1 = arith.extui %x1 : i8 to i64
                    %y2 = arith.extui %x2 : i8 to i64
                    %y3 = arith.extui %x3 : i8 to i64
                    %y4 = arith.extui %x4 : i8 to i64
                    scf.yield %y1, %y2, %y3, %y4, %c0 : i64, i64, i64, i64, i64
                  } else {
                    %rb:5 = scf.if %isrgb -> (i64, i64, i64, i64, i64) {
                      %x1 = llvm.load %p1 : !llvm.ptr -> i8
                      %x2 = llvm.load %p2 : !llvm.ptr -> i8
                      %x3 = llvm.load %p3 : !llvm.ptr -> i8
                      %y1 = arith.extui %x1 : i8 to i64
                      %y2 = arith.extui %x2 : i8 to i64
                      %y3 = arith.extui %x3 : i8 to i64
                      scf.yield %y1, %y2, %y3, %pa, %c0 : i64, i64, i64, i64, i64
                    } else {
                      %isidx = arith.cmpi eq, %tag, %c0 : i64
                      %ri:5 = scf.if %isidx -> (i64, i64, i64, i64, i64) {
                        %slot = arith.andi %b, %c63 : i64
                        %o = arith.muli %slot, %c4 : i64
                        %q0 = llvm.getelementptr %index[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                        %q1 = llvm.getelementptr %q0[1] : (!llvm.ptr) -> !llvm.ptr, i8
                        %q2 = llvm.getelementptr %q0[2] : (!llvm.ptr) -> !llvm.ptr, i8
                        %q3 = llvm.getelementptr %q0[3] : (!llvm.ptr) -> !llvm.ptr, i8
                        %x0 = llvm.load %q0 : !llvm.ptr -> i8
                        %x1 = llvm.load %q1 : !llvm.ptr -> i8
                        %x2 = llvm.load %q2 : !llvm.ptr -> i8
                        %x3 = llvm.load %q3 : !llvm.ptr -> i8
                        %y0 = arith.extui %x0 : i8 to i64
                        %y1 = arith.extui %x1 : i8 to i64
                        %y2 = arith.extui %x2 : i8 to i64
                        %y3 = arith.extui %x3 : i8 to i64
                        scf.yield %y0, %y1, %y2, %y3, %c0 : i64, i64, i64, i64, i64
                      } else {
                        %isdiff = arith.cmpi eq, %tag, %c1 : i64
                        %rdf:5 = scf.if %isdiff -> (i64, i64, i64, i64, i64) {
                          %t4 = arith.shrui %b, %c4 : i64
                          %t2 = arith.shrui %b, %c2 : i64
                          %dr0 = arith.andi %t4, %c3 : i64
                          %dg0 = arith.andi %t2, %c3 : i64
                          %db0 = arith.andi %b, %c3 : i64
                          %dr = arith.subi %dr0, %c2 : i64
                          %dg = arith.subi %dg0, %c2 : i64
                          %db = arith.subi %db0, %c2 : i64
                          %nr0 = arith.addi %pr, %dr : i64
                          %ng0 = arith.addi %pg, %dg : i64
                          %nb0 = arith.addi %pb, %db : i64
                          %nr = arith.andi %nr0, %c255 : i64
                          %ng = arith.andi %ng0, %c255 : i64
                          %nb = arith.andi %nb0, %c255 : i64
                          scf.yield %nr, %ng, %nb, %pa, %c0 : i64, i64, i64, i64, i64
                        } else {
                          %rl:5 = scf.if %isluma -> (i64, i64, i64, i64, i64) {
                            %x1 = llvm.load %p1 : !llvm.ptr -> i8
                            %b2 = arith.extui %x1 : i8 to i64
                            %dg0 = arith.andi %b, %c63 : i64
                            %hi = arith.shrui %b2, %c4 : i64
                            %drg0 = arith.andi %hi, %c15 : i64
                            %dbg0 = arith.andi %b2, %c15 : i64
                            %dg = arith.subi %dg0, %c32 : i64
                            %drg = arith.subi %drg0, %c8 : i64
                            %dbg = arith.subi %dbg0, %c8 : i64
                            %r1 = arith.addi %pr, %dg : i64
                            %g1 = arith.addi %pg, %dg : i64
                            %b1 = arith.addi %pb, %dg : i64
                            %r2 = arith.addi %r1, %drg : i64
                            %b3 = arith.addi %b1, %dbg : i64
                            %nr = arith.andi %r2, %c255 : i64
                            %ng = arith.andi %g1, %c255 : i64
                            %nb = arith.andi %b3, %c255 : i64
                            scf.yield %nr, %ng, %nb, %pa, %c0 : i64, i64, i64, i64, i64
                          } else {
                            %rr = arith.andi %b, %c63 : i64
                            scf.yield %pr, %pg, %pb, %pa, %rr : i64, i64, i64, i64, i64
                          }
                          scf.yield %rl#0, %rl#1, %rl#2, %rl#3, %rl#4 : i64, i64, i64, i64, i64
                        }
                        scf.yield %rdf#0, %rdf#1, %rdf#2, %rdf#3, %rdf#4 : i64, i64, i64, i64, i64
                      }
                      scf.yield %ri#0, %ri#1, %ri#2, %ri#3, %ri#4 : i64, i64, i64, i64, i64
                    }
                    scf.yield %rb#0, %rb#1, %rb#2, %rb#3, %rb#4 : i64, i64, i64, i64, i64
                  }
                  scf.yield %ro#0, %ro#1, %ro#2, %ro#3, %npos, %ro#4, %false : i64, i64, i64, i64, i64, i64, i1
                } else {
                  scf.yield %pr, %pg, %pb, %pa, %pos, %run, %true : i64, i64, i64, i64, i64, i64, i1
                }
                scf.yield %rf#0, %rf#1, %rf#2, %rf#3, %rf#4, %rf#5, %rf#6 : i64, i64, i64, i64, i64, i64, i1
              } else {
                scf.yield %pr, %pg, %pb, %pa, %pos, %run, %true : i64, i64, i64, i64, i64, i64, i1
              }
              scf.yield %rc#0, %rc#1, %rc#2, %rc#3, %rc#4, %rc#5, %rc#6 : i64, i64, i64, i64, i64, i64, i1
            }
            %ni = scf.if %nx#6 -> i64 {
              scf.yield %i : i64
            } else {
              %r8 = arith.trunci %nx#0 : i64 to i8
              %g8 = arith.trunci %nx#1 : i64 to i8
              %b8 = arith.trunci %nx#2 : i64 to i8
              %a8 = arith.trunci %nx#3 : i64 to i8
              %o = arith.muli %i, %c4 : i64
              %q0 = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %q1 = llvm.getelementptr %q0[1] : (!llvm.ptr) -> !llvm.ptr, i8
              %q2 = llvm.getelementptr %q0[2] : (!llvm.ptr) -> !llvm.ptr, i8
              %q3 = llvm.getelementptr %q0[3] : (!llvm.ptr) -> !llvm.ptr, i8
              llvm.store %r8, %q0 : i8, !llvm.ptr
              llvm.store %g8, %q1 : i8, !llvm.ptr
              llvm.store %b8, %q2 : i8, !llvm.ptr
              llvm.store %a8, %q3 : i8, !llvm.ptr
              %hr = arith.muli %nx#0, %c3 : i64
              %hg = arith.muli %nx#1, %c5 : i64
              %hb = arith.muli %nx#2, %c7 : i64
              %ha = arith.muli %nx#3, %c11 : i64
              %h0 = arith.addi %hr, %hg : i64
              %h1 = arith.addi %h0, %hb : i64
              %h2 = arith.addi %h1, %ha : i64
              %slot = arith.andi %h2, %c63 : i64
              %so = arith.muli %slot, %c4 : i64
              %x0 = llvm.getelementptr %index[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %x1 = llvm.getelementptr %x0[1] : (!llvm.ptr) -> !llvm.ptr, i8
              %x2 = llvm.getelementptr %x0[2] : (!llvm.ptr) -> !llvm.ptr, i8
              %x3 = llvm.getelementptr %x0[3] : (!llvm.ptr) -> !llvm.ptr, i8
              llvm.store %r8, %x0 : i8, !llvm.ptr
              llvm.store %g8, %x1 : i8, !llvm.ptr
              llvm.store %b8, %x2 : i8, !llvm.ptr
              llvm.store %a8, %x3 : i8, !llvm.ptr
              %i1 = arith.addi %i, %c1 : i64
              scf.yield %i1 : i64
            }
            scf.yield %nx#4, %ni, %nx#0, %nx#1, %nx#2, %nx#3, %nx#5, %nx#6 : i64, i64, i64, i64, i64, i64, i64, i1
          }
          %res = arith.select %st#7, %m1, %n : i64
          scf.yield %res : i64
        } else {
          scf.yield %m1 : i64
        }
        scf.yield %rd : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %rm : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }
}
