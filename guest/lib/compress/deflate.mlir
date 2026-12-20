// DEFLATE (RFC 1951) decompressor.
//
//   inflate_stream(dst, cap, src, len, used, last) -> decompressed bytes or
//       a negative error; stores in *used (i64) the input bytes consumed,
//       so container formats (zlib) can find their trailer.  last = 1:
//       through the final block (a whole raw DEFLATE stream); last = 0: one
//       segment of a stream compressed in independent pieces
//       (deflate_encode with last = 0), through the
//       block that exhausts the input, a final block being malformed (-3);
//       a back-reference before the segment's start is -6, so a segment
//       that inflates is independent of the ones before it.
//
// Errors: -1 output exceeds cap, -2 input truncated, -3 invalid block type or
// stored length mismatch, -4 invalid code lengths (over-subscribed or
// incomplete Huffman code, repeat without a previous length, missing
// end-of-block code), -5 invalid literal/length or distance symbol, -6
// distance beyond the start of the output, -7 out of memory.
//
// Inflate: stored, fixed and dynamic Huffman blocks.  Codes are decoded
// through libdeflate-style tables (deflate_decompress.c build_decode_table):
// a main table indexed by the next 11 (literal/length), 10 (distance) or 7
// (code-length code) bits whose u32 entries carry the literal, or the length
// or distance base with its extra-bit count, or end-of-block, and the bits
// to consume; codes longer than the main index hang subtables off their
// first bits, so every symbol is one or two lookups and no base/extra table
// is read in the loop.  A literal is followed by a second literal from the
// same refill when the next entry is one.  The fixed codes' tables are
// built at the call's first fixed block and kept until a dynamic block
// replaces them.  The bit reader (after libdeflate's
// decompress_template.h) keeps its state in registers through a block and
// refills once per symbol with one unaligned 8-byte load while 8 input
// bytes remain (at least 56 bits then hold a whole length/distance pair),
// bytewise with zero padding past the input end; it fails with -2 as soon
// as more bits were consumed than exist.  Matches at distances of 8 or
// more copy 8 bytes per step while 8 bytes of slack remain before cap,
// distance 1 is a byte fill, the rest bytewise.  Measured by
// test_codec_seq_bench (1 MiB of word text at level 6, one CPU of a loaded
// host): 217 MB/s bytewise refill with a 10-bit table and bit-serial
// fallback, 372 with the register reader, +7 % (A/B, two boots each) with
// these tables.
// Time O(n + output + table sizes per block), space O(1) beyond a 36 KiB
// table area (heap, per call).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr

  llvm.mlir.global internal constant @lbase(dense<[3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]> : tensor<29xi16>) : !llvm.array<29 x i16>
  llvm.mlir.global internal constant @lext(dense<[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0]> : tensor<29xi8>) : !llvm.array<29 x i8>
  llvm.mlir.global internal constant @dbase(dense<[1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577]> : tensor<30xi16>) : !llvm.array<30 x i16>
  llvm.mlir.global internal constant @dext(dense<[0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]> : tensor<30xi8>) : !llvm.array<30 x i8>
  // Transmission order of the code-length code lengths (RFC 1951 3.2.7).
  llvm.mlir.global internal constant @clorder(dense<[16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]> : tensor<19xi8>) : !llvm.array<19 x i8>

  // ---- memory helpers -----------------------------------------------------

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %a : i8, !llvm.ptr
    return
  }
  func.func private @ld16(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %a : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  func.func private @st16(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %t = arith.trunci %v : i64 to i16
    llvm.store %t, %a : i16, !llvm.ptr
    return
  }

  func.func private @ld32u(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @st32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %a : i32, !llvm.ptr
    return
  }

  func.func private @lbase_at(%i: i64) -> i64 {
    %g = llvm.mlir.addressof @lbase : !llvm.ptr
    %v = func.call @ld16(%g, %i) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  func.func private @lext_at(%i: i64) -> i64 {
    %g = llvm.mlir.addressof @lext : !llvm.ptr
    %v = func.call @ld8(%g, %i) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  func.func private @dbase_at(%i: i64) -> i64 {
    %g = llvm.mlir.addressof @dbase : !llvm.ptr
    %v = func.call @ld16(%g, %i) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  func.func private @dext_at(%i: i64) -> i64 {
    %g = llvm.mlir.addressof @dext : !llvm.ptr
    %v = func.call @ld8(%g, %i) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  func.func private @clorder_at(%i: i64) -> i64 {
    %g = llvm.mlir.addressof @clorder : !llvm.ptr
    %v = func.call @ld8(%g, %i) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  func.func private @mask(%n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %b = arith.shli %c1, %n : i64
    %m = arith.subi %b, %c1 : i64
    return %m : i64
  }

  // Low n bits of code, reversed (Huffman codes are sent MSB first).
  func.func private @bitrev(%code: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r:2 = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %c0, %c = %code) -> (i64, i64) : i64 {
      %b = arith.andi %c, %c1 : i64
      %sh = arith.shli %acc, %c1 : i64
      %acc1 = arith.ori %sh, %b : i64
      %c2 = arith.shrui %c, %c1 : i64
      scf.yield %acc1, %c2 : i64, i64
    }
    return %r#0 : i64
  }

  // ---- inflate --------------------------------------------------------------
  //
  // Reader state: @inflate_state (guest/layout/deflate.mlir), on the stack.
  // Decoding tables: @inflate_tables, one heap block per call.

  // Tops the bit buffer up to more than 56 bits (zeros past the input end).
  func.func private @refill(%ctx: !llvm.ptr, %src: !llvm.ptr) {
    %len = layout.load %ctx, @inflate_state::@len : !llvm.ptr -> i64
    %pos = layout.load %ctx, @inflate_state::@pos : !llvm.ptr -> i64
    %buf = layout.load %ctx, @inflate_state::@bitbuf : !llvm.ptr -> i64
    %cnt = layout.load %ctx, @inflate_state::@bitcnt : !llvm.ptr -> i64
    %r:3 = func.call @refill_r(%src, %len, %pos, %buf, %cnt) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
    layout.store %r#0, %ctx, @inflate_state::@pos : i64, !llvm.ptr
    layout.store %r#1, %ctx, @inflate_state::@bitbuf : i64, !llvm.ptr
    layout.store %r#2, %ctx, @inflate_state::@bitcnt : i64, !llvm.ptr
    return
  }

  // Next n (<= 16) bits, LSB first.
  func.func private @bits(%ctx: !llvm.ptr, %src: !llvm.ptr, %n: i64) -> i64 {
    %cnt0 = layout.load %ctx, @inflate_state::@bitcnt : !llvm.ptr -> i64
    %low = arith.cmpi ult, %cnt0, %n : i64
    scf.if %low {
      func.call @refill(%ctx, %src) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %buf = layout.load %ctx, @inflate_state::@bitbuf : !llvm.ptr -> i64
    %cnt = layout.load %ctx, @inflate_state::@bitcnt : !llvm.ptr -> i64
    %m = func.call @mask(%n) : (i64) -> i64
    %v = arith.andi %buf, %m : i64
    %buf1 = arith.shrui %buf, %n : i64
    %cnt1 = arith.subi %cnt, %n : i64
    layout.store %buf1, %ctx, @inflate_state::@bitbuf : i64, !llvm.ptr
    layout.store %cnt1, %ctx, @inflate_state::@bitcnt : i64, !llvm.ptr
    return %v : i64
  }

  // True when more bits were consumed than the input holds.
  func.func private @overrun(%ctx: !llvm.ptr) -> i1 {
    %c3 = arith.constant 3 : i64
    %len = layout.load %ctx, @inflate_state::@len : !llvm.ptr -> i64
    %pos = layout.load %ctx, @inflate_state::@pos : !llvm.ptr -> i64
    %cnt = layout.load %ctx, @inflate_state::@bitcnt : !llvm.ptr -> i64
    %pb = arith.shli %pos, %c3 : i64
    %used = arith.subi %pb, %cnt : i64
    %lb = arith.shli %len, %c3 : i64
    %over = arith.cmpi ugt, %used, %lb : i64
    return %over : i1
  }

  // Decoding tables (libdeflate's decompress_template.h / deflate_decompress.c
  // build_decode_table, zlib's inflate_table subtables): a main table of 2^tb
  // u32 entries indexed by the next tb input bits; codes of at most tb bits
  // fill every entry their bits prefix, longer codes go through a subtable of
  // 2^(maxlen - tb) entries hung off their first tb bits.  Entry: bits 0-4 the
  // bits to consume at its level, 5-7 the kind (0 literal / plain symbol, 1
  // base + extra bits, 2 end of block, 3 subtable, 4 not a code), 8-12 the
  // extra bit count (subtable: its index bits), 16-31 the literal, symbol,
  // base (length 3..258, distance 1..24577) or the subtable's first entry.

  // Entry of symbol sym without its length bits, for alphabet alpha (0
  // literal/length, 1 distance, 2 code-length codes).
  func.func private @tentry(%alpha: i64, %sym: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c256 = arith.constant 256 : i64
    %c257 = arith.constant 257 : i64
    %c286 = arith.constant 286 : i64
    %plain = arith.shli %sym, %c16 : i64
    %islit = arith.cmpi eq, %alpha, %c0 : i64
    %isdist = arith.cmpi eq, %alpha, %c1 : i64
    %r = scf.if %islit -> (i64) {
      %lit = arith.cmpi ult, %sym, %c256 : i64
      %eob = arith.cmpi eq, %sym, %c256 : i64
      %len = arith.cmpi ult, %sym, %c286 : i64
      %x = scf.if %lit -> (i64) {
        scf.yield %plain : i64
      } else {
        %y = scf.if %eob -> (i64) {
          scf.yield %c64 : i64
        } else {
          %z = scf.if %len -> (i64) {
            %i = arith.subi %sym, %c257 : i64
            %b = func.call @lbase_at(%i) : (i64) -> i64
            %x2 = func.call @lext_at(%i) : (i64) -> i64
            %e = func.call @base_entry(%b, %x2) : (i64, i64) -> i64
            scf.yield %e : i64
          } else {
            scf.yield %c128 : i64
          }
          scf.yield %z : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      %x = scf.if %isdist -> (i64) {
        %ok = arith.cmpi ult, %sym, %c30 : i64
        %y = scf.if %ok -> (i64) {
          %b = func.call @dbase_at(%sym) : (i64) -> i64
          %x2 = func.call @dext_at(%sym) : (i64) -> i64
          %e = func.call @base_entry(%b, %x2) : (i64, i64) -> i64
          scf.yield %e : i64
        } else {
          scf.yield %c128 : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %plain : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func private @base_entry(%base: i64, %extra: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %b = arith.shli %base, %c16 : i64
    %x = arith.shli %extra, %c8 : i64
    %e0 = arith.ori %b, %x : i64
    %e = arith.ori %e0, %c32 : i64
    return %e : i64
  }

  // Builds the table of tb index bits at tab for the n code lengths at lens
  // of alphabet alpha (count: 16 i16 per-length counts, sorted: symbols in
  // canonical order, offs: scratch).  Returns 0 for a complete code, > 0
  // for an incomplete one (bit patterns of no code decode as kind 4), < 0
  // for an over-subscribed one (table not built).
  func.func private @tbuild(%lens: !llvm.ptr, %n: i64, %alpha: i64, %tab: !llvm.ptr, %tb: i64,
                            %count: !llvm.ptr, %sorted: !llvm.ptr, %offs: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c96 = arith.constant 96 : i64
    %c128 = arith.constant 128 : i64
    %z8 = arith.constant 0 : i8
    %u0 = llvm.call @memset(%count, %z8, %c32) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    scf.for %s = %c0 to %n step %c1 : i64 {
      %l = func.call @ld8(%lens, %s) : (!llvm.ptr, i64) -> i64
      %k = func.call @ld16(%count, %l) : (!llvm.ptr, i64) -> i64
      %k1 = arith.addi %k, %c1 : i64
      func.call @st16(%count, %l, %k1) : (!llvm.ptr, i64, i64) -> ()
    }
    %left = scf.for %l = %c1 to %c16 step %c1 iter_args(%lf = %c1) -> (i64) : i64 {
      %neg = arith.cmpi slt, %lf, %c0 : i64
      %nl = scf.if %neg -> (i64) {
        scf.yield %lf : i64
      } else {
        %d = arith.shli %lf, %c1 : i64
        %k = func.call @ld16(%count, %l) : (!llvm.ptr, i64) -> i64
        %r = arith.subi %d, %k : i64
        scf.yield %r : i64
      }
      scf.yield %nl : i64
    }
    %fits = arith.cmpi sge, %left, %c0 : i64
    scf.if %fits {
      // Symbols in canonical order (by length, then symbol).
      func.call @st16(%offs, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
      scf.for %l = %c1 to %c15 step %c1 : i64 {
        %o = func.call @ld16(%offs, %l) : (!llvm.ptr, i64) -> i64
        %k = func.call @ld16(%count, %l) : (!llvm.ptr, i64) -> i64
        %o1 = arith.addi %o, %k : i64
        %l1 = arith.addi %l, %c1 : i64
        func.call @st16(%offs, %l1, %o1) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.for %s = %c0 to %n step %c1 : i64 {
        %l = func.call @ld8(%lens, %s) : (!llvm.ptr, i64) -> i64
        %used = arith.cmpi ne, %l, %c0 : i64
        scf.if %used {
          %o = func.call @ld16(%offs, %l) : (!llvm.ptr, i64) -> i64
          func.call @st16(%sorted, %o, %s) : (!llvm.ptr, i64, i64) -> ()
          %o1 = arith.addi %o, %c1 : i64
          func.call @st16(%offs, %l, %o1) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      // The longest code length present sizes the subtables.
      %maxlen = scf.for %l = %c1 to %c16 step %c1 iter_args(%m = %c0) -> (i64) : i64 {
        %k = func.call @ld16(%count, %l) : (!llvm.ptr, i64) -> i64
        %has = arith.cmpi ne, %k, %c0 : i64
        %m1 = arith.select %has, %l, %m : i64
        scf.yield %m1 : i64
      }
      %sb0 = arith.subi %maxlen, %tb : i64
      %sb = arith.maxsi %sb0, %c0 : i64
      %size = arith.shli %c1, %tb : i64
      %subn = arith.shli %c1, %sb : i64
      scf.for %i = %c0 to %size step %c1 : i64 {
        func.call @st32(%tab, %i, %c128) : (!llvm.ptr, i64, i64) -> ()
      }
      %tmask = func.call @mask(%tb) : (i64) -> i64
      %e:3 = scf.for %l = %c1 to %c16 step %c1 iter_args(%code = %c0, %idx = %c0, %next = %size) -> (i64, i64, i64) : i64 {
        %k = func.call @ld16(%count, %l) : (!llvm.ptr, i64) -> i64
        %short = arith.cmpi ule, %l, %tb : i64
        %nx = scf.for %j = %c0 to %k step %c1 iter_args(%nxt = %next) -> (i64) : i64 {
          %cj = arith.addi %code, %j : i64
          %ij = arith.addi %idx, %j : i64
          %sym = func.call @ld16(%sorted, %ij) : (!llvm.ptr, i64) -> i64
          %rev = func.call @bitrev(%cj, %l) : (i64, i64) -> i64
          %t0 = func.call @tentry(%alpha, %sym) : (i64, i64) -> i64
          %kind0 = arith.andi %t0, %c128 : i64
          %valid = arith.cmpi eq, %kind0, %c0 : i64
          %nxt2 = scf.if %short -> (i64) {
            %ent0 = arith.ori %t0, %l : i64
            %ent = arith.select %valid, %ent0, %t0 : i64
            %step = arith.shli %c1, %l : i64
            scf.for %f = %rev to %size step %step : i64 {
              func.call @st32(%tab, %f, %ent) : (!llvm.ptr, i64, i64) -> ()
            }
            scf.yield %nxt : i64
          } else {
            // Subtable of the first tb bits, made on first use.
            %pre = arith.andi %rev, %tmask : i64
            %m = func.call @ld32u(%tab, %pre) : (!llvm.ptr, i64) -> i64
            %c224 = arith.constant 224 : i64
            %mk = arith.andi %m, %c224 : i64
            %issub = arith.cmpi eq, %mk, %c96 : i64
            %off:2 = scf.if %issub -> (i64, i64) {
              %o = arith.shrui %m, %c16 : i64
              scf.yield %o, %nxt : i64, i64
            } else {
              %se = arith.addi %nxt, %subn : i64
              scf.for %i = %nxt to %se step %c1 : i64 {
                func.call @st32(%tab, %i, %c128) : (!llvm.ptr, i64, i64) -> ()
              }
              %ob = arith.shli %nxt, %c16 : i64
              %sbb = arith.shli %sb, %c8 : i64
              %h0 = arith.ori %ob, %sbb : i64
              %h1 = arith.ori %h0, %c96 : i64
              %h = arith.ori %h1, %tb : i64
              func.call @st32(%tab, %pre, %h) : (!llvm.ptr, i64, i64) -> ()
              scf.yield %nxt, %se : i64, i64
            }
            %sl = arith.subi %l, %tb : i64
            %ent0 = arith.ori %t0, %sl : i64
            %ent = arith.select %valid, %ent0, %t0 : i64
            %lo = arith.shrui %rev, %tb : i64
            %step = arith.shli %c1, %sl : i64
            %s0 = arith.addi %off#0, %lo : i64
            %se2 = arith.addi %off#0, %subn : i64
            scf.for %f = %s0 to %se2 step %step : i64 {
              func.call @st32(%tab, %f, %ent) : (!llvm.ptr, i64, i64) -> ()
            }
            scf.yield %off#1 : i64
          }
          scf.yield %nxt2 : i64
        }
        %code1 = arith.addi %code, %k : i64
        %code2 = arith.shli %code1, %c1 : i64
        %idx1 = arith.addi %idx, %k : i64
        scf.yield %code2, %idx1, %nx : i64, i64, i64
      }
    }
    return %left : i64
  }

  // The entry for the low bits of buf (at least 15 valid) in the table of tb
  // index bits: (entry, total bits it consumes); kind 4 for no code.
  func.func private @tdec(%buf: i64, %tab: !llvm.ptr, %tb: i64) -> (i64, i64) {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c31 = arith.constant 31 : i64
    %c96 = arith.constant 96 : i64
    %c224 = arith.constant 224 : i64
    %m = func.call @mask(%tb) : (i64) -> i64
    %i = arith.andi %buf, %m : i64
    %e = func.call @ld32u(%tab, %i) : (!llvm.ptr, i64) -> i64
    %k = arith.andi %e, %c224 : i64
    %sub = arith.cmpi eq, %k, %c96 : i64
    %r:2 = scf.if %sub -> (i64, i64) {
      %sb0 = arith.shrui %e, %c8 : i64
      %sb = arith.andi %sb0, %c31 : i64
      %off = arith.shrui %e, %c16 : i64
      %b2 = arith.shrui %buf, %tb : i64
      %sm = func.call @mask(%sb) : (i64) -> i64
      %j0 = arith.andi %b2, %sm : i64
      %j = arith.addi %off, %j0 : i64
      %e2 = func.call @ld32u(%tab, %j) : (!llvm.ptr, i64) -> i64
      %l2 = arith.andi %e2, %c31 : i64
      %t = arith.addi %l2, %tb : i64
      scf.yield %e2, %t : i64, i64
    } else {
      %l = arith.andi %e, %c31 : i64
      scf.yield %e, %l : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // One code-length code symbol through the reader state; -5 for a bit
  // pattern that is not a code.
  func.func private @decode_cl(%ctx: !llvm.ptr, %src: !llvm.ptr, %tab: !llvm.ptr) -> i64 {
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %c0 = arith.constant 0 : i64
    %cm5 = arith.constant -5 : i64
    %cnt0 = layout.load %ctx, @inflate_state::@bitcnt : !llvm.ptr -> i64
    %low = arith.cmpi ult, %cnt0, %c15 : i64
    scf.if %low {
      func.call @refill(%ctx, %src) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %buf = layout.load %ctx, @inflate_state::@bitbuf : !llvm.ptr -> i64
    %cnt = layout.load %ctx, @inflate_state::@bitcnt : !llvm.ptr -> i64
    %d:2 = func.call @tdec(%buf, %tab, %c7) : (i64, !llvm.ptr, i64) -> (i64, i64)
    %bad0 = arith.andi %d#0, %c128 : i64
    %bad = arith.cmpi ne, %bad0, %c0 : i64
    %b1 = arith.shrui %buf, %d#1 : i64
    %n1 = arith.subi %cnt, %d#1 : i64
    %b2 = arith.select %bad, %buf, %b1 : i64
    %n2 = arith.select %bad, %cnt, %n1 : i64
    layout.store %b2, %ctx, @inflate_state::@bitbuf : i64, !llvm.ptr
    layout.store %n2, %ctx, @inflate_state::@bitcnt : i64, !llvm.ptr
    %sym = arith.shrui %d#0, %c16 : i64
    %r = arith.select %bad, %cm5, %sym : i64
    return %r : i64
  }

  // Bit reader refill in registers: with 8 input bytes left, one unaligned
  // 8-byte load ORed in above the valid bits, so at least 56 bits are valid
  // afterwards and the input advances by the whole bytes taken (libdeflate's
  // branchless REFILL_BITS_BRANCHLESS: the bits loaded beyond the count are
  // the next input bits, ORed in again identically next time); near the
  // end, bytewise with zeros past the input.  Returns (pos, buf, cnt).
  func.func private @refill_r(%src: !llvm.ptr, %len: i64, %pos: i64, %buf: i64, %cnt: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %c63 = arith.constant 63 : i64
    %p8 = arith.addi %pos, %c8 : i64
    %word = arith.cmpi ule, %p8, %len : i64
    %r:3 = scf.if %word -> (i64, i64, i64) {
      %q = llvm.getelementptr %src[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i64
      %sh = arith.shli %v, %cnt : i64
      %b1 = arith.ori %buf, %sh : i64
      %room = arith.subi %c63, %cnt : i64
      %nb = arith.shrui %room, %c3 : i64
      %p1 = arith.addi %pos, %nb : i64
      %n1 = arith.ori %cnt, %c56 : i64
      scf.yield %p1, %b1, %n1 : i64, i64, i64
    } else {
      %w:3 = scf.while (%p = %pos, %b = %buf, %n = %cnt) : (i64, i64, i64) -> (i64, i64, i64) {
        %more = arith.cmpi ule, %n, %c56 : i64
        scf.condition(%more) %p, %b, %n : i64, i64, i64
      } do {
      ^bb0(%p: i64, %b: i64, %n: i64):
        %in = arith.cmpi ult, %p, %len : i64
        %x = scf.if %in -> (i64) {
          %v = func.call @ld8(%src, %p) : (!llvm.ptr, i64) -> i64
          scf.yield %v : i64
        } else {
          scf.yield %c0 : i64
        }
        // Bits an earlier word refill left above n are this same input.
        %sh = arith.shli %x, %n : i64
        %b1 = arith.ori %b, %sh : i64
        %n1 = arith.addi %n, %c8 : i64
        %p1 = arith.addi %p, %c1 : i64
        scf.yield %p1, %b1, %n1 : i64, i64, i64
      }
      scf.yield %w#0, %w#1, %w#2 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // Copies the match of n bytes at distance dist ending the output at
  // dst[op + n]: 8 bytes per step when dist >= 8 and 8 bytes of slack
  // remain before cap (writes up to 7 bytes past op + n), a byte fill for
  // dist 1, else bytewise.
  func.func private @inf_copy(%dst: !llvm.ptr, %cap: i64, %op: i64, %dist: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %from = arith.subi %op, %dist : i64
    %end = arith.addi %op, %n : i64
    %e8 = arith.addi %end, %c8 : i64
    %slack = arith.cmpi ule, %e8, %cap : i64
    %far = arith.cmpi uge, %dist, %c8 : i64
    %wide = arith.andi %slack, %far : i1
    scf.if %wide {
      scf.for %k = %c0 to %n step %c8 : i64 {
        %si = arith.addi %from, %k : i64
        %di = arith.addi %op, %k : i64
        %sa = llvm.getelementptr %dst[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %da = llvm.getelementptr %dst[%di] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %sa {alignment = 1 : i64} : !llvm.ptr -> i64
        llvm.store %v, %da {alignment = 1 : i64} : i64, !llvm.ptr
      }
    } else {
      %run = arith.cmpi eq, %dist, %c1 : i64
      scf.if %run {
        %bv = func.call @ld8(%dst, %from) : (!llvm.ptr, i64) -> i64
        %b8 = arith.trunci %bv : i64 to i8
        %dp = llvm.getelementptr %dst[%op] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u = llvm.call @memset(%dp, %b8, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      } else {
        scf.for %k = %c0 to %n step %c1 : i64 {
          %si = arith.addi %from, %k : i64
          %di = arith.addi %op, %k : i64
          %byte = func.call @ld8(%dst, %si) : (!llvm.ptr, i64) -> i64
          func.call @st8(%dst, %di, %byte) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    }
    return
  }

  // Decodes the compressed data of one Huffman block with the literal/length
  // table lit (11 index bits) and the distance table dist (10).  Returns 0
  // at end-of-block or a negative error.  The reader state lives in
  // registers for the whole block: one refill per step leaves at least 56
  // bits, enough for a length code (15), its extra bits (5), a distance code
  // (15) and its extra bits (13), or for two literals (libdeflate decodes a
  // second literal without refilling the same way).
  func.func private @codes(%ctx: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr, %lit: !llvm.ptr, %dist: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c224 = arith.constant 224 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %cm5 = arith.constant -5 : i64
    %cm6 = arith.constant -6 : i64
    %cap = layout.load %ctx, @inflate_state::@cap : !llvm.ptr -> i64
    %op0 = layout.load %ctx, @inflate_state::@out : !llvm.ptr -> i64
    %len = layout.load %ctx, @inflate_state::@len : !llvm.ptr -> i64
    %pos0 = layout.load %ctx, @inflate_state::@pos : !llvm.ptr -> i64
    %buf0 = layout.load %ctx, @inflate_state::@bitbuf : !llvm.ptr -> i64
    %cnt0 = layout.load %ctx, @inflate_state::@bitcnt : !llvm.ptr -> i64
    %lbits = arith.shli %len, %c3 : i64
    // st: 1 running, 0 end of block, < 0 error.
    %fin:5 = scf.while (%op = %op0, %pos = %pos0, %buf = %buf0, %cnt = %cnt0, %st = %c1)
        : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %run = arith.cmpi eq, %st, %c1 : i64
      scf.condition(%run) %op, %pos, %buf, %cnt, %st : i64, i64, i64, i64, i64
    } do {
    ^bb0(%op: i64, %pos: i64, %buf: i64, %cnt: i64, %st: i64):
      %rf:3 = func.call @refill_r(%src, %len, %pos, %buf, %cnt) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
      %d1:2 = func.call @tdec(%rf#1, %lit, %c11) : (i64, !llvm.ptr, i64) -> (i64, i64)
      %k1 = arith.andi %d1#0, %c224 : i64
      %v1 = arith.shrui %d1#0, %c16 : i64
      %b1 = arith.shrui %rf#1, %d1#1 : i64
      %n1 = arith.subi %rf#2, %d1#1 : i64
      %islit = arith.cmpi eq, %k1, %c0 : i64
      %islen = arith.cmpi eq, %k1, %c32 : i64
      %iseob = arith.cmpi eq, %k1, %c64 : i64
      %nx:4 = scf.if %islit -> (i64, i64, i64, i64) {
        %room = arith.cmpi ult, %op, %cap : i64
        %a:4 = scf.if %room -> (i64, i64, i64, i64) {
          func.call @st8(%dst, %op, %v1) : (!llvm.ptr, i64, i64) -> ()
          %op1 = arith.addi %op, %c1 : i64
          // A second literal from the same refill.
          %d2:2 = func.call @tdec(%b1, %lit, %c11) : (i64, !llvm.ptr, i64) -> (i64, i64)
          %k2 = arith.andi %d2#0, %c224 : i64
          %lit2 = arith.cmpi eq, %k2, %c0 : i64
          %room2 = arith.cmpi ult, %op1, %cap : i64
          %two = arith.andi %lit2, %room2 : i1
          %b:3 = scf.if %two -> (i64, i64, i64) {
            %v2 = arith.shrui %d2#0, %c16 : i64
            func.call @st8(%dst, %op1, %v2) : (!llvm.ptr, i64, i64) -> ()
            %op2 = arith.addi %op1, %c1 : i64
            %b2 = arith.shrui %b1, %d2#1 : i64
            %n2 = arith.subi %n1, %d2#1 : i64
            scf.yield %op2, %b2, %n2 : i64, i64, i64
          } else {
            scf.yield %op1, %b1, %n1 : i64, i64, i64
          }
          scf.yield %b#0, %b#1, %b#2, %c1 : i64, i64, i64, i64
        } else {
          scf.yield %op, %b1, %n1, %cm1 : i64, i64, i64, i64
        }
        scf.yield %a#0, %a#1, %a#2, %a#3 : i64, i64, i64, i64
      } else {
        %c:4 = scf.if %islen -> (i64, i64, i64, i64) {
          %lx0 = arith.shrui %d1#0, %c8 : i64
          %lx = arith.andi %lx0, %c31 : i64
          %lm = func.call @mask(%lx) : (i64) -> i64
          %le = arith.andi %b1, %lm : i64
          %b2 = arith.shrui %b1, %lx : i64
          %n2 = arith.subi %n1, %lx : i64
          %mlen = arith.addi %v1, %le : i64
          %dd:2 = func.call @tdec(%b2, %dist, %c10) : (i64, !llvm.ptr, i64) -> (i64, i64)
          %dk = arith.andi %dd#0, %c224 : i64
          %b3 = arith.shrui %b2, %dd#1 : i64
          %n3 = arith.subi %n2, %dd#1 : i64
          %dok = arith.cmpi eq, %dk, %c32 : i64
          %f:4 = scf.if %dok -> (i64, i64, i64, i64) {
            %db = arith.shrui %dd#0, %c16 : i64
            %dx0 = arith.shrui %dd#0, %c8 : i64
            %dx = arith.andi %dx0, %c31 : i64
            %dm = func.call @mask(%dx) : (i64) -> i64
            %de = arith.andi %b3, %dm : i64
            %b4 = arith.shrui %b3, %dx : i64
            %n4 = arith.subi %n3, %dx : i64
            %dst0 = arith.addi %db, %de : i64
            %far = arith.cmpi ugt, %dst0, %op : i64
            %end = arith.addi %op, %mlen : i64
            %big = arith.cmpi ugt, %end, %cap : i64
            %e1 = arith.select %big, %cm1, %c1 : i64
            %e2 = arith.select %far, %cm6, %e1 : i64
            %ok = arith.cmpi eq, %e2, %c1 : i64
            scf.if %ok {
              func.call @inf_copy(%dst, %cap, %op, %dst0, %mlen) : (!llvm.ptr, i64, i64, i64, i64) -> ()
            }
            %opn = arith.select %ok, %end, %op : i64
            scf.yield %opn, %b4, %n4, %e2 : i64, i64, i64, i64
          } else {
            scf.yield %op, %b3, %n3, %cm5 : i64, i64, i64, i64
          }
          scf.yield %f#0, %f#1, %f#2, %f#3 : i64, i64, i64, i64
        } else {
          %e = arith.select %iseob, %c0, %cm5 : i64
          scf.yield %op, %b1, %n1, %e : i64, i64, i64, i64
        }
        scf.yield %c#0, %c#1, %c#2, %c#3 : i64, i64, i64, i64
      }
      // More bits consumed than the input holds: truncated.
      %pb = arith.shli %rf#0, %c3 : i64
      %used = arith.subi %pb, %nx#2 : i64
      %ov = arith.cmpi ugt, %used, %lbits : i64
      %st1 = arith.select %ov, %cm2, %nx#3 : i64
      scf.yield %nx#0, %rf#0, %nx#1, %nx#2, %st1 : i64, i64, i64, i64, i64
    }
    layout.store %fin#0, %ctx, @inflate_state::@out : i64, !llvm.ptr
    layout.store %fin#1, %ctx, @inflate_state::@pos : i64, !llvm.ptr
    layout.store %fin#2, %ctx, @inflate_state::@bitbuf : i64, !llvm.ptr
    layout.store %fin#3, %ctx, @inflate_state::@bitcnt : i64, !llvm.ptr
    return %fin#4 : i64
  }

  func.func private @stored(%ctx: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cffff = arith.constant 65535 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %cm3 = arith.constant -3 : i64
    %len = layout.load %ctx, @inflate_state::@len : !llvm.ptr -> i64
    %pos0 = layout.load %ctx, @inflate_state::@pos : !llvm.ptr -> i64
    %cnt = layout.load %ctx, @inflate_state::@bitcnt : !llvm.ptr -> i64
    %cap = layout.load %ctx, @inflate_state::@cap : !llvm.ptr -> i64
    %op = layout.load %ctx, @inflate_state::@out : !llvm.ptr -> i64
    // Skip to the byte boundary and return whole buffered bytes to the input.
    %back = arith.shrui %cnt, %c3 : i64
    %pos = arith.subi %pos0, %back : i64
    layout.store %c0, %ctx, @inflate_state::@bitbuf : i64, !llvm.ptr
    layout.store %c0, %ctx, @inflate_state::@bitcnt : i64, !llvm.ptr
    %hdrend = arith.addi %pos, %c4 : i64
    %hdrok = arith.cmpi ule, %hdrend, %len : i64
    %r:2 = scf.if %hdrok -> (i64, i64) {
      %b0 = func.call @ld8(%src, %pos) : (!llvm.ptr, i64) -> i64
      %p1 = arith.addi %pos, %c1 : i64
      %b1 = func.call @ld8(%src, %p1) : (!llvm.ptr, i64) -> i64
      %p2 = arith.addi %pos, %c2 : i64
      %b2 = func.call @ld8(%src, %p2) : (!llvm.ptr, i64) -> i64
      %p3 = arith.addi %pos, %c3 : i64
      %b3 = func.call @ld8(%src, %p3) : (!llvm.ptr, i64) -> i64
      %h1 = arith.shli %b1, %c8 : i64
      %n = arith.ori %b0, %h1 : i64
      %h3 = arith.shli %b3, %c8 : i64
      %nn = arith.ori %b2, %h3 : i64
      %inv = arith.xori %nn, %cffff : i64
      %match = arith.cmpi eq, %n, %inv : i64
      %s:2 = scf.if %match -> (i64, i64) {
        %iend = arith.addi %hdrend, %n : i64
        %oend = arith.addi %op, %n : i64
        %inok = arith.cmpi ule, %iend, %len : i64
        %outok = arith.cmpi ule, %oend, %cap : i64
        %t:2 = scf.if %inok -> (i64, i64) {
          %u:2 = scf.if %outok -> (i64, i64) {
            %d = llvm.getelementptr %dst[%op] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %sp = llvm.getelementptr %src[%hdrend] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %x = llvm.call @memcpy(%d, %sp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            layout.store %oend, %ctx, @inflate_state::@out : i64, !llvm.ptr
            scf.yield %iend, %c0 : i64, i64
          } else {
            scf.yield %iend, %cm1 : i64, i64
          }
          scf.yield %u#0, %u#1 : i64, i64
        } else {
          scf.yield %pos, %cm2 : i64, i64
        }
        scf.yield %t#0, %t#1 : i64, i64
      } else {
        scf.yield %pos, %cm3 : i64, i64
      }
      scf.yield %s#0, %s#1 : i64, i64
    } else {
      scf.yield %pos, %cm2 : i64, i64
    }
    layout.store %r#0, %ctx, @inflate_state::@pos : i64, !llvm.ptr
    return %r#1 : i64
  }

  // A fixed-Huffman block (RFC 1951 3.2.6): the fixed codes' tables are
  // built into the table area at the first fixed block of a call and kept
  // until a dynamic block replaces them.
  func.func private @fixed(%ctx: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr, %tab: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c30 = arith.constant 30 : i64
    %c144 = arith.constant 144 : i64
    %c256 = arith.constant 256 : i64
    %c280 = arith.constant 280 : i64
    %c288 = arith.constant 288 : i64
    %lit = layout.addr %tab, @inflate_tables::@lit : !llvm.ptr
    %dist = layout.addr %tab, @inflate_tables::@dist : !llvm.ptr
    %have = layout.load %tab, @inflate_tables::@fixed : !llvm.ptr -> i64
    %need = arith.cmpi eq, %have, %c0 : i64
    scf.if %need {
      %lens = layout.addr %tab, @inflate_tables::@lens : !llvm.ptr
      %count = layout.addr %tab, @inflate_tables::@lcount : !llvm.ptr
      %sorted = layout.addr %tab, @inflate_tables::@sorted : !llvm.ptr
      %offs = layout.addr %tab, @inflate_tables::@offs : !llvm.ptr
      scf.for %s = %c0 to %c288 step %c1 : i64 {
        %a = arith.cmpi ult, %s, %c144 : i64
        %b = arith.cmpi ult, %s, %c256 : i64
        %c = arith.cmpi ult, %s, %c280 : i64
        %l2 = arith.select %c, %c7, %c8 : i64
        %l1 = arith.select %b, %c9, %l2 : i64
        %l = arith.select %a, %c8, %l1 : i64
        func.call @st8(%lens, %s, %l) : (!llvm.ptr, i64, i64) -> ()
      }
      %e1 = func.call @tbuild(%lens, %c288, %c0, %lit, %c11, %count, %sorted, %offs) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.for %s = %c0 to %c30 step %c1 : i64 {
        func.call @st8(%lens, %s, %c5) : (!llvm.ptr, i64, i64) -> ()
      }
      %e2 = func.call @tbuild(%lens, %c30, %c1, %dist, %c10, %count, %sorted, %offs) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      layout.store %c1, %tab, @inflate_tables::@fixed : i64, !llvm.ptr
    }
    %r = func.call @codes(%ctx, %src, %dst, %lit, %dist) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // Accepts a built code: complete, incomplete with exactly one code, or
  // empty (any use of an empty code then fails to decode), as RFC 1951 3.2.7
  // permits for a single distance code.
  func.func private @code_ok(%err: i64, %n: i64, %count: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = func.call @ld16(%count, %c0) : (!llvm.ptr, i64) -> i64
    %used = arith.subi %n, %zero : i64
    %complete = arith.cmpi eq, %err, %c0 : i64
    %pos = arith.cmpi sgt, %err, %c0 : i64
    %one = arith.cmpi eq, %used, %c1 : i64
    %single = arith.andi %pos, %one : i1
    %none = arith.cmpi eq, %used, %c0 : i64
    %ok0 = arith.ori %complete, %single : i1
    %ok = arith.ori %ok0, %none : i1
    return %ok : i1
  }

  func.func private @dynamic(%ctx: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr, %tab: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c19 = arith.constant 19 : i64
    %c30 = arith.constant 30 : i64
    %c256 = arith.constant 256 : i64
    %c257 = arith.constant 257 : i64
    %c286 = arith.constant 286 : i64
    %cm4 = arith.constant -4 : i64
    %lit = layout.addr %tab, @inflate_tables::@lit : !llvm.ptr
    %dist = layout.addr %tab, @inflate_tables::@dist : !llvm.ptr
    %cl = layout.addr %tab, @inflate_tables::@cl : !llvm.ptr
    %lcount = layout.addr %tab, @inflate_tables::@lcount : !llvm.ptr
    %dcount = layout.addr %tab, @inflate_tables::@dcount : !llvm.ptr
    %ccount = layout.addr %tab, @inflate_tables::@ccount : !llvm.ptr
    %sorted = layout.addr %tab, @inflate_tables::@sorted : !llvm.ptr
    %lens = layout.addr %tab, @inflate_tables::@lens : !llvm.ptr
    %offs = layout.addr %tab, @inflate_tables::@offs : !llvm.ptr
    %c10 = arith.constant 10 : i64
    %c11b = arith.constant 11 : i64
    %c2b = arith.constant 2 : i64
    // The literal/length and distance tables are rebuilt below.
    layout.store %c0, %tab, @inflate_tables::@fixed : i64, !llvm.ptr
    %h0 = func.call @bits(%ctx, %src, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %hlit = arith.addi %h0, %c257 : i64
    %h1 = func.call @bits(%ctx, %src, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %hdist = arith.addi %h1, %c1 : i64
    %h2 = func.call @bits(%ctx, %src, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %hclen = arith.addi %h2, %c4 : i64
    %litbad = arith.cmpi ugt, %hlit, %c286 : i64
    %distbad = arith.cmpi ugt, %hdist, %c30 : i64
    %hbad = arith.ori %litbad, %distbad : i1
    %res = scf.if %hbad -> (i64) {
      scf.yield %cm4 : i64
    } else {
      scf.for %i = %c0 to %c19 step %c1 : i64 {
        func.call @st8(%lens, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.for %i = %c0 to %hclen step %c1 : i64 {
        %v = func.call @bits(%ctx, %src, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %o = func.call @clorder_at(%i) : (i64) -> i64
        func.call @st8(%lens, %o, %v) : (!llvm.ptr, i64, i64) -> ()
      }
      %e0 = func.call @tbuild(%lens, %c19, %c2b, %cl, %c7, %ccount, %sorted, %offs) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %clbad = arith.cmpi ne, %e0, %c0 : i64
      %r1 = scf.if %clbad -> (i64) {
        scf.yield %cm4 : i64
      } else {
        %total = arith.addi %hlit, %hdist : i64
        %rd:2 = scf.while (%idx = %c0, %st = %c0) : (i64, i64) -> (i64, i64) {
          %more = arith.cmpi ult, %idx, %total : i64
          %ok = arith.cmpi eq, %st, %c0 : i64
          %go = arith.andi %more, %ok : i1
          scf.condition(%go) %idx, %st : i64, i64
        } do {
        ^bb0(%idx: i64, %st: i64):
          %s = func.call @decode_cl(%ctx, %src, %cl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %bad = arith.cmpi slt, %s, %c0 : i64
          %islen = arith.cmpi ult, %s, %c16 : i64
          %nx:2 = scf.if %bad -> (i64, i64) {
            scf.yield %idx, %cm4 : i64, i64
          } else {
            %a:2 = scf.if %islen -> (i64, i64) {
              func.call @st8(%lens, %idx, %s) : (!llvm.ptr, i64, i64) -> ()
              %idx1 = arith.addi %idx, %c1 : i64
              scf.yield %idx1, %c0 : i64, i64
            } else {
              %is16 = arith.cmpi eq, %s, %c16 : i64
              %is17 = arith.cmpi eq, %s, %c17 : i64
              %nb = arith.select %is17, %c3, %c7 : i64
              %nbits = arith.select %is16, %c2, %nb : i64
              %bs = arith.select %is17, %c3, %c11 : i64
              %base = arith.select %is16, %c3, %bs : i64
              %x = func.call @bits(%ctx, %src, %nbits) : (!llvm.ptr, !llvm.ptr, i64) -> i64
              %rep = arith.addi %base, %x : i64
              %first = arith.cmpi eq, %idx, %c0 : i64
              %noprev = arith.andi %is16, %first : i1
              %pi = arith.subi %idx, %c1 : i64
              %prev = scf.if %noprev -> (i64) {
                scf.yield %c0 : i64
              } else {
                %v = scf.if %is16 -> (i64) {
                  %pv = func.call @ld8(%lens, %pi) : (!llvm.ptr, i64) -> i64
                  scf.yield %pv : i64
                } else {
                  scf.yield %c0 : i64
                }
                scf.yield %v : i64
              }
              %end = arith.addi %idx, %rep : i64
              %over = arith.cmpi ugt, %end, %total : i64
              %err = arith.ori %noprev, %over : i1
              %b:2 = scf.if %err -> (i64, i64) {
                scf.yield %idx, %cm4 : i64, i64
              } else {
                scf.for %k = %idx to %end step %c1 : i64 {
                  func.call @st8(%lens, %k, %prev) : (!llvm.ptr, i64, i64) -> ()
                }
                scf.yield %end, %c0 : i64, i64
              }
              scf.yield %b#0, %b#1 : i64, i64
            }
            scf.yield %a#0, %a#1 : i64, i64
          }
          scf.yield %nx#0, %nx#1 : i64, i64
        }
        %rdbad = arith.cmpi ne, %rd#1, %c0 : i64
        %r2 = scf.if %rdbad -> (i64) {
          scf.yield %rd#1 : i64
        } else {
          %eob = func.call @ld8(%lens, %c256) : (!llvm.ptr, i64) -> i64
          %haseob = arith.cmpi ne, %eob, %c0 : i64
          %e1 = func.call @tbuild(%lens, %hlit, %c0, %lit, %c11b, %lcount, %sorted, %offs) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %ok1 = func.call @code_ok(%e1, %hlit, %lcount) : (i64, i64, !llvm.ptr) -> i1
          %dl = llvm.getelementptr %lens[%hlit] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %e2 = func.call @tbuild(%dl, %hdist, %c1, %dist, %c10, %dcount, %sorted, %offs) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %ok2 = func.call @code_ok(%e2, %hdist, %dcount) : (i64, i64, !llvm.ptr) -> i1
          %ok12 = arith.andi %ok1, %ok2 : i1
          %good = arith.andi %ok12, %haseob : i1
          %r3 = scf.if %good -> (i64) {
            %c = func.call @codes(%ctx, %src, %dst, %lit, %dist) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
            scf.yield %c : i64
          } else {
            scf.yield %cm4 : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    return %res : i64
  }

  func.func @inflate_stream(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %used: !llvm.ptr, %last: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm2 = arith.constant -2 : i64
    %cm3 = arith.constant -3 : i64
    %cm7 = arith.constant -7 : i64
    %tabsz = layout.size @inflate_tables
    %tab = llvm.call @alloc(%tabsz) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %nomem = llvm.icmp "eq" %tab, %null : !llvm.ptr
    %res = scf.if %nomem -> (i64) {
      scf.yield %cm7 : i64
    } else {
      %ctxsz = layout.size @inflate_state
      %ctx = llvm.alloca %ctxsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      layout.store %len, %ctx, @inflate_state::@len : i64, !llvm.ptr
      layout.store %c0, %ctx, @inflate_state::@pos : i64, !llvm.ptr
      layout.store %c0, %ctx, @inflate_state::@bitbuf : i64, !llvm.ptr
      layout.store %c0, %ctx, @inflate_state::@bitcnt : i64, !llvm.ptr
      layout.store %cap, %ctx, @inflate_state::@cap : i64, !llvm.ptr
      layout.store %c0, %ctx, @inflate_state::@out : i64, !llvm.ptr
      layout.store %c0, %tab, @inflate_tables::@fixed : i64, !llvm.ptr
      // st: 0 more blocks follow, 1 the stream (or segment) is done, < 0
      // error.  A segment (last = 0) ends at the block that leaves the
      // input exhausted; a final block in it is malformed.
      %seg = arith.cmpi eq, %last, %c0 : i64
      %st = scf.while (%s = %c0) : (i64) -> i64 {
        %more = arith.cmpi eq, %s, %c0 : i64
        scf.condition(%more) %s : i64
      } do {
      ^bb0(%s: i64):
        %hdr = func.call @bits(%ctx, %src, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %final = arith.andi %hdr, %c1 : i64
        %type = arith.shrui %hdr, %c1 : i64
        %is0 = arith.cmpi eq, %type, %c0 : i64
        %is1 = arith.cmpi eq, %type, %c1 : i64
        %is2 = arith.cmpi eq, %type, %c2 : i64
        %r = scf.if %is0 -> (i64) {
          %x = func.call @stored(%ctx, %src, %dst) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          %y = scf.if %is1 -> (i64) {
            %x = func.call @fixed(%ctx, %src, %dst, %tab) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
            scf.yield %x : i64
          } else {
            %z = scf.if %is2 -> (i64) {
              %x = func.call @dynamic(%ctx, %src, %dst, %tab) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
              scf.yield %x : i64
            } else {
              scf.yield %cm3 : i64
            }
            scf.yield %z : i64
          }
          scf.yield %y : i64
        }
        %ov = func.call @overrun(%ctx) : (!llvm.ptr) -> i1
        %r1 = arith.select %ov, %cm2, %r : i64
        %bad = arith.cmpi slt, %r1, %c0 : i64
        %isfinal = arith.cmpi ne, %final, %c0 : i64
        %segfinal = arith.andi %seg, %isfinal : i1
        %pos = layout.load %ctx, @inflate_state::@pos : !llvm.ptr -> i64
        %cnt = layout.load %ctx, @inflate_state::@bitcnt : !llvm.ptr -> i64
        %back = arith.shrui %cnt, %c3 : i64
        %consumed = arith.subi %pos, %back : i64
        %drained = arith.cmpi uge, %consumed, %len : i64
        %segend = arith.andi %seg, %drained : i1
        %fin1 = arith.select %segend, %c1, %final : i64
        %fin = arith.select %segfinal, %cm3, %fin1 : i64
        %next = arith.select %bad, %r1, %fin : i64
        scf.yield %next : i64
      }
      %done = arith.cmpi eq, %st, %c1 : i64
      %out = scf.if %done -> (i64) {
        %pos = layout.load %ctx, @inflate_state::@pos : !llvm.ptr -> i64
        %cnt = layout.load %ctx, @inflate_state::@bitcnt : !llvm.ptr -> i64
        %back = arith.shrui %cnt, %c3 : i64
        %consumed = arith.subi %pos, %back : i64
        llvm.store %consumed, %used : i64, !llvm.ptr
        %op = layout.load %ctx, @inflate_state::@out : !llvm.ptr -> i64
        scf.yield %op : i64
      } else {
        scf.yield %st : i64
      }
      llvm.call @free(%tab) : (!llvm.ptr) -> ()
      scf.yield %out : i64
    }
    return %res : i64
  }
}
