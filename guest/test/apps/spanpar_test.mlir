// Parallel shell paths over stored objects (the `store` case), each against
// a test-local serial reference:
//
//   test_span_grep_wc  a 3 MiB text object (line i: "line <i> ", i * 7
//       mod 53 filler bytes, "needle" when i mod 997 = 0) read as a span
//       (`obj ls | grep -E '^0x<id> ' | obj read | ...`): `grep needle`, `grep -E ne+dle` and
//       `grep -F zzz needle` must print exactly the matching lines in order
//       (apps/cmd_text.mlir C-a31: chunks matched in parallel, emitted in
//       order), `wc` exactly "<lines> <words> <bytes>" of a scalar count.
//       Prints "bench: grep span 3MiB <us> us", "bench: grep -E span ...",
//       "bench: wc span 3MiB ..." (median of 3).
//   test_encode_flac_batch  a 10 s stereo FLAC object (flac_encode level 5)
//       through `encode wav 0x<id>`: the new WAV must hold exactly the
//       source samples (media/codec/flac.mlir flac_decode_all, C-a27: frames
//       located, decoded in parallel, MD5 in its own task).  Prints
//       "bench: encode wav from flac 10s <us> us".
//   test_encode_gif_ids  `encode gif -d 5` of eight 320x240 PNG objects
//       (C-a32: sources decoded as a task group; C-a17: frames encoded in
//       parallel) must report 320x240 and decode with gif_info to 8 images.
//       Prints "bench: encode gif 8 ids 320x240 <us> us".
//   test_media_probe_par  `media 0x<id>` of a synthetic 20000-packet MPEG
//       transport stream (20 PIDs, every 1000th packet without its sync
//       byte, PCRs in packets 12345 and 15000) must report "mpegts 19980
//       packets, 16 pids" and the PCR of packet 12345 (base 4886718345,
//       extension 300, written per ISO/IEC 13818-1) (apps/cmd_media.mlir
//       C-a28: packet reductions in parallel), and of a three-page Ogg
//       stream whose second page has a wrong checksum "seq 0, crc ok",
//       "seq 1, crc bad", "seq 2, crc ok" (CRCs checked in parallel with the
//       table-driven ogg_crc32 against a test-local bitwise CRC).  Prints
//       "bench: media mpegts 3.6MiB <us> us".
// Every object created is deleted again.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @attr_delete_object(!llvm.ptr, i64) -> i64
  llvm.func @flac_encode(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @png_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_img_synth(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  func.func private @t_bench3(!llvm.ptr, i64, i64, i64)
  llvm.func @serial_out(!llvm.ptr, i64)
  llvm.func @puts(!llvm.ptr)

  llvm.mlir.global internal constant @m_out("spanpar output of: \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @w_line("line \00")
  llvm.mlir.global internal constant @w_needle("needle")
  llvm.mlir.global internal constant @p_read("obj ls | grep -E '^0x\00")
  llvm.mlir.global internal constant @s_grep(" ' | obj read | grep needle\00")
  llvm.mlir.global internal constant @s_grepe(" ' | obj read | grep -E ne+dle\00")
  llvm.mlir.global internal constant @s_grepf(" ' | obj read | grep -F zzz needle\00")
  llvm.mlir.global internal constant @s_wc(" ' | obj read | wc\00")
  llvm.mlir.global internal constant @s_none("\00")
  llvm.mlir.global internal constant @p_encwav("encode wav 0x\00")
  llvm.mlir.global internal constant @p_encgif("encode gif -d 5\00")
  llvm.mlir.global internal constant @h_wav("encode: wav 2ch 44100Hz 441000 frames -> 0x\00")
  llvm.mlir.global internal constant @h_gif("encode: gif 320x240 -> 0x\00")
  llvm.mlir.global internal constant @b_grep("grep span 3MiB\00")
  llvm.mlir.global internal constant @b_grepe("grep -E span 3MiB\00")
  llvm.mlir.global internal constant @b_wc("wc span 3MiB\00")
  llvm.mlir.global internal constant @b_flac("encode wav from flac 10s\00")
  llvm.mlir.global internal constant @p_media("media 0x\00")
  llvm.mlir.global internal constant @w_ts("media: mpegts 19980 packets, 16 pids\0A")
  llvm.mlir.global internal constant @w_pcr("media: mpegts pcr 4886718345 ext 300\0A")
  llvm.mlir.global internal constant @w_og0(" seq 0, crc ok\0A")
  llvm.mlir.global internal constant @w_og1(" seq 1, crc bad\0A")
  llvm.mlir.global internal constant @w_og2(" seq 2, crc ok\0A")
  llvm.mlir.global internal constant @b_ts("media mpegts 3.6MiB\00")
  llvm.mlir.global internal constant @b_gif("encode gif 8 ids 320x240\00")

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
  // s[0, n) at p + at; the new end.
  func.func private @app(%p: !llvm.ptr, %at: i64, %s: !llvm.ptr, %n: i64) -> i64 {
    %d = llvm.getelementptr %p[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memcpy(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %e = arith.addi %at, %n : i64
    return %e : i64
  }
  // Decimal v at p + at; the new end.
  func.func private @app_u(%p: !llvm.ptr, %at: i64, %v: i64, %base: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %d = llvm.getelementptr %p[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %k = llvm.call @fmt_u64(%d, %c32, %v, %base) : (!llvm.ptr, i64, i64, i64) -> i64
    %e = arith.addi %at, %k : i64
    return %e : i64
  }
  // prefix, hex id, suffix (NUL-terminated) into line.
  func.func private @cmd(%line: !llvm.ptr, %prefix: !llvm.ptr, %id: i64, %suffix: !llvm.ptr) {
    %c16 = arith.constant 16 : i64
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %pl = llvm.call @strlen(%prefix) : (!llvm.ptr) -> i64
    %a = func.call @app(%line, %c0, %prefix, %pl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %b = func.call @app_u(%line, %a, %id, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
    %sl0 = llvm.call @strlen(%suffix) : (!llvm.ptr) -> i64
    %sl = arith.addi %sl0, %c1 : i64
    %e = func.call @app(%line, %b, %suffix, %sl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return
  }
  // Runs line; (status, output length, ns).
  func.func private @timed(%line: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> (i64, i64, i64) {
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r:2 = func.call @t_sh_capture(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %mo = llvm.mlir.addressof @m_out : !llvm.ptr
    llvm.call @puts(%mo) : (!llvm.ptr) -> ()
    llvm.call @puts(%line) : (!llvm.ptr) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %c300 = arith.constant 300 : i64
    %shown = arith.minui %r#1, %c300 : i64
    llvm.call @serial_out(%out, %shown) : (!llvm.ptr, i64) -> ()
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %d = arith.subi %t1, %t0 : i64
    return %r#0, %r#1, %d : i64, i64, i64
  }
  // Runs line three times: every output must equal want[0, wn) with
  // status 0 (code); the bench line.
  func.func private @check3(%acc: i64, %line: !llvm.ptr, %out: !llvm.ptr, %cap: i64, %want: !llvm.ptr, %wn: i64,
                            %name: !llvm.ptr, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r0:3 = func.call @timed(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
    %a0 = func.call @same(%acc, %r0#0, %r0#1, %out, %want, %wn, %code) : (i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r1:3 = func.call @timed(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
    %a1 = func.call @same(%a0, %r1#0, %r1#1, %out, %want, %wn, %code) : (i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r2:3 = func.call @timed(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
    %a2 = func.call @same(%a1, %r2#0, %r2#1, %out, %want, %wn, %code) : (i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    func.call @t_bench3(%name, %r0#2, %r1#2, %r2#2) : (!llvm.ptr, i64, i64, i64) -> ()
    return %a2 : i64
  }
  func.func private @same(%acc: i64, %st: i64, %n: i64, %out: !llvm.ptr, %want: !llvm.ptr, %wn: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %s0 = arith.cmpi eq, %st, %c0 : i64
    %ln = arith.cmpi eq, %n, %wn : i64
    %ok0 = arith.andi %s0, %ln : i1
    %ok = scf.if %ok0 -> (i1) {
      %m = func.call @t_memeq(%out, %want, %wn) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @test_span_grep_wc() -> i64 attributes {test.cases = "store", test.timeout_ms = 900000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c53 = arith.constant 53 : i64
    %c997 = arith.constant 997 : i64
    %size = arith.constant 3145728 : i64
    %lim = arith.constant 3145600 : i64
    %cap = arith.constant 65536 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^nostore, ^go
  ^nostore:
    return %c1 : i64
  ^go:
    %text = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %want = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %line = llvm.alloca %c1 x !llvm.array<128 x i8> : (i64) -> !llvm.ptr
    %wl = llvm.mlir.addressof @w_line : !llvm.ptr
    %wn = llvm.mlir.addressof @w_needle : !llvm.ptr
    // Text and the expected grep output (serial reference).
    %g:3 = scf.while (%i = %c0, %pos = %c0, %wp = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %room = arith.cmpi ult, %pos, %lim : i64
      scf.condition(%room) %i, %pos, %wp : i64, i64, i64
    } do {
    ^bb0(%i: i64, %pos: i64, %wp: i64):
      %p1 = func.call @app(%text, %pos, %wl, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p2 = func.call @app_u(%text, %p1, %i, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
      %c32 = arith.constant 32 : i64
      func.call @st8(%text, %p2, %c32) : (!llvm.ptr, i64, i64) -> ()
      %p3 = arith.addi %p2, %c1 : i64
      %i7 = arith.muli %i, %c7 : i64
      %fl = arith.remui %i7, %c53 : i64
      %p4 = scf.for %k = %c0 to %fl step %c1 iter_args(%q = %p3) -> (i64) : i64 {
        // Filler: letters a..y (no "needle").
        %c25 = arith.constant 25 : i64
        %c97 = arith.constant 97 : i64
        %ik = arith.addi %i, %k : i64
        %m = arith.remui %ik, %c25 : i64
        %ch = arith.addi %m, %c97 : i64
        %c111 = arith.constant 111 : i64
        %isd = arith.cmpi eq, %m, %c3 : i64
        %ch2 = arith.select %isd, %c111, %ch : i64
        func.call @st8(%text, %q, %ch2) : (!llvm.ptr, i64, i64) -> ()
        %q1 = arith.addi %q, %c1 : i64
        scf.yield %q1 : i64
      }
      %r = arith.remui %i, %c997 : i64
      %hit = arith.cmpi eq, %r, %c0 : i64
      %p5 = scf.if %hit -> (i64) {
        %e = func.call @app(%text, %p4, %wn, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %e : i64
      } else {
        scf.yield %p4 : i64
      }
      func.call @st8(%text, %p5, %c10) : (!llvm.ptr, i64, i64) -> ()
      %p6 = arith.addi %p5, %c1 : i64
      %wp2 = scf.if %hit -> (i64) {
        %ll = arith.subi %p6, %pos : i64
        %src = llvm.getelementptr %text[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %e = func.call @app(%want, %wp, %src, %ll) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %e : i64
      } else {
        scf.yield %wp : i64
      }
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %p6, %wp2 : i64, i64, i64
    }
    %n = arith.addi %g#1, %c0 : i64
    %id = llvm.call @obj_create(%st, %c0, %text, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %cm = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
    %idok = arith.cmpi sge, %id, %c0 : i64
    %a0 = func.call @t_expect(%c0, %idok, %c2) : (i64, i1, i64) -> i64
    %pr = llvm.mlir.addressof @p_read : !llvm.ptr
    %sg = llvm.mlir.addressof @s_grep : !llvm.ptr
    func.call @cmd(%line, %pr, %id, %sg) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %bg = llvm.mlir.addressof @b_grep : !llvm.ptr
    %a1 = func.call @check3(%a0, %line, %out, %cap, %want, %g#2, %bg, %c3) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %se = llvm.mlir.addressof @s_grepe : !llvm.ptr
    func.call @cmd(%line, %pr, %id, %se) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %bge = llvm.mlir.addressof @b_grepe : !llvm.ptr
    %a2 = func.call @check3(%a1, %line, %out, %cap, %want, %g#2, %bge, %c4) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %sf = llvm.mlir.addressof @s_grepf : !llvm.ptr
    func.call @cmd(%line, %pr, %id, %sf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %r3:3 = func.call @timed(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
    %a3 = func.call @same(%a2, %r3#0, %r3#1, %out, %want, %g#2, %c5) : (i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // wc: a scalar count of lines, words (runs of non-blank bytes) and
    // bytes.
    %cnt:3 = scf.for %i = %c0 to %n step %c1 iter_args(%l = %c0, %w = %c0, %prevb = %c1) -> (i64, i64, i64) : i64 {
      %b = func.call @ld8(%text, %i) : (!llvm.ptr, i64) -> i64
      %isnl = arith.cmpi eq, %b, %c10 : i64
      %c32 = arith.constant 32 : i64
      %c9 = arith.constant 9 : i64
      %c13 = arith.constant 13 : i64
      %sp = arith.cmpi eq, %b, %c32 : i64
      %ge = arith.cmpi uge, %b, %c9 : i64
      %le = arith.cmpi ule, %b, %c13 : i64
      %ctl = arith.andi %ge, %le : i1
      %blank = arith.ori %sp, %ctl : i1
      %bz = arith.extui %blank : i1 to i64
      %pb = arith.cmpi ne, %prevb, %c0 : i64
      %t = arith.constant true
      %word = arith.xori %blank, %t : i1
      %start = arith.andi %word, %pb : i1
      %sz = arith.extui %start : i1 to i64
      %nz = arith.extui %isnl : i1 to i64
      %l1 = arith.addi %l, %nz : i64
      %w1 = arith.addi %w, %sz : i64
      scf.yield %l1, %w1, %bz : i64, i64, i64
    }
    %wcwant = llvm.alloca %c1 x !llvm.array<96 x i8> : (i64) -> !llvm.ptr
    %c32b = arith.constant 32 : i64
    %e1 = func.call @app_u(%wcwant, %c0, %cnt#0, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    func.call @st8(%wcwant, %e1, %c32b) : (!llvm.ptr, i64, i64) -> ()
    %e1a = arith.addi %e1, %c1 : i64
    %e2 = func.call @app_u(%wcwant, %e1a, %cnt#1, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    func.call @st8(%wcwant, %e2, %c32b) : (!llvm.ptr, i64, i64) -> ()
    %e2a = arith.addi %e2, %c1 : i64
    %e3 = func.call @app_u(%wcwant, %e2a, %n, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    func.call @st8(%wcwant, %e3, %c10) : (!llvm.ptr, i64, i64) -> ()
    %wcn = arith.addi %e3, %c1 : i64
    %sw = llvm.mlir.addressof @s_wc : !llvm.ptr
    func.call @cmd(%line, %pr, %id, %sw) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %bw = llvm.mlir.addressof @b_wc : !llvm.ptr
    %a4 = func.call @check3(%a3, %line, %out, %cap, %wcwant, %wcn, %bw, %c6) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %dr = llvm.call @attr_delete_object(%st, %id) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%text) : (!llvm.ptr) -> ()
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a4 : i64
  }

  // The object id after head in out[0, n) (hex up to a space), or -1.
  func.func private @new_id(%out: !llvm.ptr, %n: i64, %head: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %cm1 = arith.constant -1 : i64
    %hl = llvm.call @strlen(%head) : (!llvm.ptr) -> i64
    %long = arith.cmpi ugt, %n, %hl : i64
    %r = scf.if %long -> (i64) {
      %same = func.call @t_memeq(%out, %head, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %sp = scf.while (%i = %hl) : (i64) -> i64 {
        %in = arith.cmpi ult, %i, %n : i64
        %ns = scf.if %in -> (i1) {
          %ch = func.call @ld8(%out, %i) : (!llvm.ptr, i64) -> i64
          %x = arith.cmpi ne, %ch, %c32 : i64
          scf.yield %x : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%ns) %i : i64
      } do {
      ^bb0(%i: i64):
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1 : i64
      }
      // Parse "0x" + hex: the two bytes before the head's end are "0x".
      %h0 = arith.subi %hl, %c2 : i64
      %hp = llvm.getelementptr %out[%h0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ln = arith.subi %sp, %h0 : i64
      %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %pe = llvm.call @sh_parse_u64(%hp, %ln, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %id = llvm.load %idp : !llvm.ptr -> i64
      %pok = arith.cmpi eq, %pe, %c0 : i64
      %ok = arith.andi %same, %pok : i1
      %v = arith.select %ok, %id, %cm1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func @test_encode_flac_batch() -> i64 attributes {test.cases = "store", test.timeout_ms = 900000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %frames = arith.constant 441000 : i64
    %rate = arith.constant 44100 : i64
    %cap512 = arith.constant 512 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^nostore, ^go
  ^nostore:
    return %c1 : i64
  ^go:
    %n = arith.muli %frames, %c2 : i64
    %nb = arith.muli %n, %c2 : i64
    %pcm = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %seed = arith.constant 88172645463325252 : i64
    %u = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %t1 = arith.shli %x, %c13 : i64
      %x1 = arith.xori %x, %t1 : i64
      %t2 = arith.shrui %x1, %c7 : i64
      %x2 = arith.xori %x1, %t2 : i64
      %t3 = arith.shli %x2, %c17 : i64
      %x3 = arith.xori %x2, %t3 : i64
      %c61 = arith.constant 61 : i64
      %nz = arith.shrui %x3, %c61 : i64
      %fr = arith.shrui %i, %c1 : i64
      %sq = arith.muli %fr, %fr : i64
      %q = arith.shrui %sq, %c9 : i64
      %c4001 = arith.constant 4001 : i64
      %c2000 = arith.constant 2000 : i64
      %m = arith.remui %q, %c4001 : i64
      %tri = arith.subi %m, %c2000 : i64
      %v0 = arith.muli %tri, %c5 : i64
      %v = arith.addi %v0, %nz : i64
      %p = llvm.getelementptr %pcm[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v16 = arith.trunci %v : i64 to i16
      llvm.store %v16, %p : i16, !llvm.ptr
      scf.yield %x3 : i64
    }
    %fcap = arith.addi %nb, %cap512 : i64
    %flac = llvm.call @alloc(%fcap) : (i64) -> !llvm.ptr
    %fl = llvm.call @flac_encode(%pcm, %frames, %c2, %rate, %c5, %flac, %fcap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %fid = llvm.call @obj_create(%st, %c0, %flac, %fl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %cm = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
    %okf = arith.cmpi sge, %fid, %c0 : i64
    %a0 = func.call @t_expect(%c0, %okf, %c2) : (i64, i1, i64) -> i64
    %line = llvm.alloca %c1 x !llvm.array<128 x i8> : (i64) -> !llvm.ptr
    %pe = llvm.mlir.addressof @p_encwav : !llvm.ptr
    %nul = llvm.mlir.addressof @s_none : !llvm.ptr
    func.call @cmd(%line, %pe, %fid, %nul) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %out = llvm.call @alloc(%cap512) : (i64) -> !llvm.ptr
    %wcap0 = arith.constant 4096 : i64
    %wcap = arith.addi %nb, %wcap0 : i64
    %wav = llvm.call @alloc(%wcap) : (i64) -> !llvm.ptr
    %hw = llvm.mlir.addressof @h_wav : !llvm.ptr
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %ts = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %acc = scf.for %k = %c0 to %c3 step %c1 iter_args(%a = %a0) -> (i64) : i64 {
      %r:3 = func.call @timed(%line, %out, %cap512) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
      %tp = llvm.getelementptr %ts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %r#2, %tp : i64, !llvm.ptr
      %id = func.call @new_id(%out, %r#1, %hw) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %idok = arith.cmpi sge, %id, %c0 : i64
      %st0 = arith.cmpi eq, %r#0, %c0 : i64
      %ok0 = arith.andi %idok, %st0 : i1
      %a1 = func.call @t_expect(%a, %ok0, %c3) : (i64, i1, i64) -> i64
      %a2 = scf.if %idok -> (i64) {
        %wl = llvm.call @obj_read(%st, %id, %c0, %wav, %wcap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %pr = llvm.call @wav_parse(%wav, %wl, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %c6i = arith.constant 6 : i64
        %dofp = llvm.getelementptr %info[%c6i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %dof = llvm.load %dofp : !llvm.ptr -> i64
        %dlp = llvm.getelementptr %info[%c7] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %dl = llvm.load %dlp : !llvm.ptr -> i64
        %dp = llvm.getelementptr %wav[%dof] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %lenok = arith.cmpi eq, %dl, %nb : i64
        %pok = arith.cmpi eq, %pr, %c0 : i64
        %k0 = arith.andi %lenok, %pok : i1
        %eq = scf.if %k0 -> (i1) {
          %m = func.call @t_memeq(%dp, %pcm, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          scf.yield %m : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %dr = llvm.call @attr_delete_object(%st, %id) : (!llvm.ptr, i64) -> i64
        %a3 = func.call @t_expect(%a1, %eq, %c4) : (i64, i1, i64) -> i64
        scf.yield %a3 : i64
      } else {
        scf.yield %a1 : i64
      }
      scf.yield %a2 : i64
    }
    %t0 = llvm.load %ts : !llvm.ptr -> i64
    %t1p = llvm.getelementptr %ts[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t1 = llvm.load %t1p : !llvm.ptr -> i64
    %t2p = llvm.getelementptr %ts[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %t2 = llvm.load %t2p : !llvm.ptr -> i64
    %bf = llvm.mlir.addressof @b_flac : !llvm.ptr
    func.call @t_bench3(%bf, %t0, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
    %dr = llvm.call @attr_delete_object(%st, %fid) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%pcm) : (!llvm.ptr) -> ()
    llvm.call @free(%flac) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%wav) : (!llvm.ptr) -> ()
    return %acc : i64
  }

  func.func @test_encode_gif_ids() -> i64 attributes {test.cases = "store", test.timeout_ms = 900000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %w = arith.constant 320 : i64
    %h = arith.constant 240 : i64
    %cap512 = arith.constant 512 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^nostore, ^go
  ^nostore:
    return %c1 : i64
  ^go:
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %pcap = arith.muli %nb, %c2 : i64
    %png = llvm.call @alloc(%pcap) : (i64) -> !llvm.ptr
    %ids = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %kind = arith.remui %i, %c6 : i64
      func.call @t_img_synth(%px, %w, %h, %kind) : (!llvm.ptr, i64, i64, i64) -> ()
      %l = llvm.call @png_encode(%px, %w, %h, %c6, %png, %pcap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      %id = llvm.call @obj_create(%st, %c0, %png, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %ip : i64, !llvm.ptr
    }
    %cm = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
    // "encode gif -d 5 0x.. 0x.. ...".
    %line = llvm.alloca %c1 x !llvm.array<512 x i8> : (i64) -> !llvm.ptr
    %pg = llvm.mlir.addressof @p_encgif : !llvm.ptr
    %pl = llvm.call @strlen(%pg) : (!llvm.ptr) -> i64
    %e0 = func.call @app(%line, %c0, %pg, %pl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %end = scf.for %i = %c0 to %c8 step %c1 iter_args(%p = %e0) -> (i64) : i64 {
      %sp = arith.constant 32 : i64
      func.call @st8(%line, %p, %sp) : (!llvm.ptr, i64, i64) -> ()
      %p1 = arith.addi %p, %c1 : i64
      %c48 = arith.constant 48 : i64
      %c120 = arith.constant 120 : i64
      func.call @st8(%line, %p1, %c48) : (!llvm.ptr, i64, i64) -> ()
      %p2 = arith.addi %p1, %c1 : i64
      func.call @st8(%line, %p2, %c120) : (!llvm.ptr, i64, i64) -> ()
      %p3 = arith.addi %p2, %c1 : i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %p4 = func.call @app_u(%line, %p3, %id, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %p4 : i64
    }
    func.call @st8(%line, %end, %c0) : (!llvm.ptr, i64, i64) -> ()
    %out = llvm.call @alloc(%cap512) : (i64) -> !llvm.ptr
    %gcap = arith.muli %nb, %c8 : i64
    %gif = llvm.call @alloc(%gcap) : (i64) -> !llvm.ptr
    %hg = llvm.mlir.addressof @h_gif : !llvm.ptr
    %gi = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %ts = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %acc = scf.for %k = %c0 to %c3 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %r:3 = func.call @timed(%line, %out, %cap512) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
      %tp = llvm.getelementptr %ts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %r#2, %tp : i64, !llvm.ptr
      %id = func.call @new_id(%out, %r#1, %hg) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %idok = arith.cmpi sge, %id, %c0 : i64
      %a1 = func.call @t_expect(%a, %idok, %c3) : (i64, i1, i64) -> i64
      %a2 = scf.if %idok -> (i64) {
        %gl = llvm.call @obj_read(%st, %id, %c0, %gif, %gcap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %ri = llvm.call @gif_info(%gif, %gl, %gi) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %fp = llvm.getelementptr %gi[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %frames = llvm.load %fp : !llvm.ptr -> i64
        %dr = llvm.call @attr_delete_object(%st, %id) : (!llvm.ptr, i64) -> i64
        %ok0 = arith.cmpi eq, %ri, %c0 : i64
        %ok1 = arith.cmpi eq, %frames, %c8 : i64
        %ok = arith.andi %ok0, %ok1 : i1
        %a3 = func.call @t_expect(%a1, %ok, %c4) : (i64, i1, i64) -> i64
        scf.yield %a3 : i64
      } else {
        scf.yield %a1 : i64
      }
      scf.yield %a2 : i64
    }
    %t0 = llvm.load %ts : !llvm.ptr -> i64
    %t1p = llvm.getelementptr %ts[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t1 = llvm.load %t1p : !llvm.ptr -> i64
    %t2p = llvm.getelementptr %ts[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %t2 = llvm.load %t2p : !llvm.ptr -> i64
    %bg = llvm.mlir.addressof @b_gif : !llvm.ptr
    func.call @t_bench3(%bg, %t0, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %dr = llvm.call @attr_delete_object(%st, %id) : (!llvm.ptr, i64) -> i64
    }
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%png) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%gif) : (!llvm.ptr) -> ()
    return %acc : i64
  }

  // Whether out[0, n) contains w[0, wn).
  func.func private @contains(%out: !llvm.ptr, %n: i64, %w: !llvm.ptr, %wn: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %short = arith.cmpi ult, %n, %wn : i64
    %last = arith.subi %n, %wn : i64
    %end0 = arith.addi %last, %c1 : i64
    %end = arith.select %short, %c0, %end0 : i64
    %f = scf.for %i = %c0 to %end step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = func.call @t_memeq(%p, %w, %wn) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %z = arith.extui %m : i1 to i64
      %a1 = arith.ori %a, %z : i64
      scf.yield %a1 : i64
    }
    %r = arith.cmpi ne, %f, %c0 : i64
    return %r : i1
  }

  // The Ogg CRC (polynomial 0x04C11DB7, MSB first, init 0) bit by bit: the
  // serial reference.
  func.func private @ogg_crc_ref(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %top = arith.constant 2147483648 : i64
    %mask = arith.constant 4294967295 : i64
    %poly = arith.constant 79764919 : i64
    %crc = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b = func.call @ld8(%p, %i) : (!llvm.ptr, i64) -> i64
      %bs = arith.shli %b, %c24 : i64
      %x = arith.xori %acc, %bs : i64
      %y = scf.for %k = %c0 to %c8 step %c1 iter_args(%r = %x) -> (i64) : i64 {
        %hb = arith.andi %r, %top : i64
        %hi = arith.cmpi ne, %hb, %c0 : i64
        %sh = arith.shli %r, %c1 : i64
        %sm = arith.andi %sh, %mask : i64
        %sx = arith.xori %sm, %poly : i64
        %nr = arith.select %hi, %sx, %sm : i64
        scf.yield %nr : i64
      }
      scf.yield %y : i64
    }
    return %crc : i64
  }

  // Ogg page k at p: 255 segments of 255 bytes (65052 bytes), checksum
  // stored (+1 when bad).
  func.func private @ogg_page(%p: !llvm.ptr, %k: i64, %bad: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c22 = arith.constant 22 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %c255 = arith.constant 255 : i64
    %c282 = arith.constant 282 : i64
    %size = arith.constant 65307 : i64
    %c79 = arith.constant 79 : i64
    %c103 = arith.constant 103 : i64
    %c83 = arith.constant 83 : i64
    scf.for %i = %c0 to %size step %c1 : i64 {
      %x = arith.muli %i, %c79 : i64
      %y = arith.addi %x, %k : i64
      func.call @st8(%p, %i, %y) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @st8(%p, %c0, %c79) : (!llvm.ptr, i64, i64) -> ()
    %o1 = arith.constant 1 : i64
    func.call @st8(%p, %o1, %c103) : (!llvm.ptr, i64, i64) -> ()
    %o2 = arith.constant 2 : i64
    func.call @st8(%p, %o2, %c103) : (!llvm.ptr, i64, i64) -> ()
    %o3 = arith.constant 3 : i64
    func.call @st8(%p, %o3, %c83) : (!llvm.ptr, i64, i64) -> ()
    %o4 = arith.constant 4 : i64
    func.call @st8(%p, %o4, %c0) : (!llvm.ptr, i64, i64) -> ()
    %o5 = arith.constant 5 : i64
    func.call @st8(%p, %o5, %c0) : (!llvm.ptr, i64, i64) -> ()
    // serial 0x5eed at 14, sequence k at 18 (little-endian).
    %o14 = arith.constant 14 : i64
    %o15 = arith.constant 15 : i64
    %o16 = arith.constant 16 : i64
    %o17 = arith.constant 17 : i64
    %c237 = arith.constant 237 : i64
    %c94 = arith.constant 94 : i64
    func.call @st8(%p, %o14, %c237) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%p, %o15, %c94) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%p, %o16, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%p, %o17, %c0) : (!llvm.ptr, i64, i64) -> ()
    %o18 = arith.constant 18 : i64
    func.call @st8(%p, %o18, %k) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %oi = arith.addi %c22, %i : i64
      %in = arith.cmpi uge, %oi, %c26 : i64
      scf.if %in {
      } else {
        func.call @st8(%p, %oi, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    // 19..21: rest of the sequence number.
    %o19 = arith.constant 19 : i64
    %o20 = arith.constant 20 : i64
    %o21 = arith.constant 21 : i64
    func.call @st8(%p, %o19, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%p, %o20, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%p, %o21, %c0) : (!llvm.ptr, i64, i64) -> ()
    // granule 6..13 = 0
    %o6 = arith.constant 6 : i64
    %o14b = arith.constant 14 : i64
    scf.for %i = %o6 to %o14b step %c1 : i64 {
      func.call @st8(%p, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @st8(%p, %c26, %c255) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c27 to %c282 step %c1 : i64 {
      func.call @st8(%p, %i, %c255) : (!llvm.ptr, i64, i64) -> ()
    }
    %crc = func.call @ogg_crc_ref(%p, %size) : (!llvm.ptr, i64) -> i64
    %crc2 = arith.addi %crc, %bad : i64
    %m32 = arith.constant 4294967295 : i64
    %crc3 = arith.andi %crc2, %m32 : i64
    scf.for %i = %c0 to %o4 step %c1 : i64 {
      %sh = arith.muli %i, %c8 : i64
      %b = arith.shrui %crc3, %sh : i64
      %o = arith.addi %c22, %i : i64
      func.call @st8(%p, %o, %b) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func @test_media_probe_par() -> i64 attributes {test.cases = "store", test.timeout_ms = 900000 : i64} {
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
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c25 = arith.constant 25 : i64
    %c188 = arith.constant 188 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c1000 = arith.constant 1000 : i64
    %c999 = arith.constant 999 : i64
    %npk = arith.constant 20000 : i64
    %cap = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^nostore, ^go
  ^nostore:
    return %c1 : i64
  ^go:
    %tsn = arith.muli %npk, %c188 : i64
    %ts = llvm.call @alloc(%tsn) : (i64) -> !llvm.ptr
    %base = arith.constant 4886718345 : i64
    %ext = arith.constant 300 : i64
    %pcr1 = arith.constant 12345 : i64
    %pcr2 = arith.constant 15000 : i64
    scf.for %i = %c0 to %npk step %c1 : i64 {
      %o = arith.muli %i, %c188 : i64
      %pk = llvm.getelementptr %ts[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.for %j = %c0 to %c188 step %c1 : i64 {
        func.call @st8(%pk, %j, %c255) : (!llvm.ptr, i64, i64) -> ()
      }
      %r = arith.remui %i, %c1000 : i64
      %nosync = arith.cmpi eq, %r, %c999 : i64
      %c71 = arith.constant 71 : i64
      %sync = arith.select %nosync, %c0, %c71 : i64
      func.call @st8(%pk, %c0, %sync) : (!llvm.ptr, i64, i64) -> ()
      %i7 = arith.muli %i, %c7 : i64
      %pm = arith.remui %i7, %c20 : i64
      %pid = arith.addi %pm, %c256 : i64
      %ph = arith.shrui %pid, %c8 : i64
      func.call @st8(%pk, %c1, %ph) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%pk, %c2, %pid) : (!llvm.ptr, i64, i64) -> ()
      %is1 = arith.cmpi eq, %i, %pcr1 : i64
      %is2 = arith.cmpi eq, %i, %pcr2 : i64
      %pcr = arith.ori %is1, %is2 : i1
      %c16x = arith.constant 15 : i64
      %ccl = arith.andi %i, %c16x : i64
      %c48 = arith.constant 48 : i64
      %afc = arith.select %pcr, %c48, %c16 : i64
      %b3 = arith.ori %afc, %ccl : i64
      func.call @st8(%pk, %c3, %b3) : (!llvm.ptr, i64, i64) -> ()
      scf.if %pcr {
        %b = arith.select %is1, %base, %c1000 : i64
        func.call @st8(%pk, %c4, %c7) : (!llvm.ptr, i64, i64) -> ()
        func.call @st8(%pk, %c5, %c16) : (!llvm.ptr, i64, i64) -> ()
        %v6 = arith.shrui %b, %c25 : i64
        func.call @st8(%pk, %c6, %v6) : (!llvm.ptr, i64, i64) -> ()
        %v7 = arith.shrui %b, %c17 : i64
        func.call @st8(%pk, %c7, %v7) : (!llvm.ptr, i64, i64) -> ()
        %v8 = arith.shrui %b, %c9 : i64
        func.call @st8(%pk, %c8, %v8) : (!llvm.ptr, i64, i64) -> ()
        %v9 = arith.shrui %b, %c1 : i64
        func.call @st8(%pk, %c9, %v9) : (!llvm.ptr, i64, i64) -> ()
        %lb = arith.andi %b, %c1 : i64
        %c128 = arith.constant 128 : i64
        %c126 = arith.constant 126 : i64
        %lbs = arith.muli %lb, %c128 : i64
        %eh = arith.shrui %ext, %c8 : i64
        %v10a = arith.ori %lbs, %c126 : i64
        %v10 = arith.ori %v10a, %eh : i64
        func.call @st8(%pk, %c10, %v10) : (!llvm.ptr, i64, i64) -> ()
        func.call @st8(%pk, %c11, %ext) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %tid = llvm.call @obj_create(%st, %c0, %ts, %tsn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // Three Ogg pages, the second with a wrong checksum.
    %pg = arith.constant 65307 : i64
    %ogn = arith.muli %pg, %c3 : i64
    %og = llvm.call @alloc(%ogn) : (i64) -> !llvm.ptr
    scf.for %k = %c0 to %c3 step %c1 : i64 {
      %o = arith.muli %k, %pg : i64
      %p = llvm.getelementptr %og[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bad = arith.cmpi eq, %k, %c1 : i64
      %bz = arith.extui %bad : i1 to i64
      func.call @ogg_page(%p, %k, %bz) : (!llvm.ptr, i64, i64) -> ()
    }
    %oid = llvm.call @obj_create(%st, %c0, %og, %ogn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %cm = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
    %line = llvm.alloca %c1 x !llvm.array<128 x i8> : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %pm0 = llvm.mlir.addressof @p_media : !llvm.ptr
    %none = llvm.mlir.addressof @s_none : !llvm.ptr
    func.call @cmd(%line, %pm0, %tid, %none) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %wts = llvm.mlir.addressof @w_ts : !llvm.ptr
    %wpcr = llvm.mlir.addressof @w_pcr : !llvm.ptr
    %c37 = arith.constant 37 : i64
    %tsr = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %acc = scf.for %k = %c0 to %c3 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %r:3 = func.call @timed(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
      %tp = llvm.getelementptr %tsr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %r#2, %tp : i64, !llvm.ptr
      %h1 = func.call @contains(%out, %r#1, %wts, %c37) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %h2 = func.call @contains(%out, %r#1, %wpcr, %c37) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %a1 = func.call @t_expect(%a, %h1, %c2) : (i64, i1, i64) -> i64
      %a2 = func.call @t_expect(%a1, %h2, %c3) : (i64, i1, i64) -> i64
      scf.yield %a2 : i64
    }
    %t0 = llvm.load %tsr : !llvm.ptr -> i64
    %t1p = llvm.getelementptr %tsr[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t1 = llvm.load %t1p : !llvm.ptr -> i64
    %t2p = llvm.getelementptr %tsr[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %t2 = llvm.load %t2p : !llvm.ptr -> i64
    %bts = llvm.mlir.addressof @b_ts : !llvm.ptr
    func.call @t_bench3(%bts, %t0, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @cmd(%line, %pm0, %oid, %none) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %ro:3 = func.call @timed(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64)
    %w0 = llvm.mlir.addressof @w_og0 : !llvm.ptr
    %w1 = llvm.mlir.addressof @w_og1 : !llvm.ptr
    %w2 = llvm.mlir.addressof @w_og2 : !llvm.ptr
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16b = arith.constant 16 : i64
    %g0 = func.call @contains(%out, %ro#1, %w0, %c15) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %g1 = func.call @contains(%out, %ro#1, %w1, %c16b) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %g2 = func.call @contains(%out, %ro#1, %w2, %c15) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %b0 = func.call @t_expect(%acc, %g0, %c4) : (i64, i1, i64) -> i64
    %b1 = func.call @t_expect(%b0, %g1, %c5) : (i64, i1, i64) -> i64
    %b2 = func.call @t_expect(%b1, %g2, %c6) : (i64, i1, i64) -> i64
    %d1 = llvm.call @attr_delete_object(%st, %tid) : (!llvm.ptr, i64) -> i64
    %d2 = llvm.call @attr_delete_object(%st, %oid) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%ts) : (!llvm.ptr) -> ()
    llvm.call @free(%og) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %b2 : i64
  }
}
