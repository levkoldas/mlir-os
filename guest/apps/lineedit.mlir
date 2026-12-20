// Shell line editor: one editing layer driven by structured actions, a
// VT100 byte parser and echo for the serial console on top, and an
// LE_HIST-line (32) history ring (spec §17.2).  The split follows GNU
// Readline's bindable commands and rustyline's Cmd / Movement enums: key
// bindings (here the VT parser of le_feed, or the on-screen shell's key
// events) only name actions, and the action layer (le_action, le_insert)
// does all editing.
// The line is a piece table (lib/container/piecetab.mlir), one structure
// for short and long lines: a recalled history entry is held by
// reference, typing extends one piece, and a line may be up to LE_MAX
// (65535) bytes.
//
// Text is UTF-8 and edited by extended grapheme clusters (UAX #29,
// lib/text/segment.mlir): the cursor moves over, and backspace / delete
// remove, a whole user-perceived character (a base and its combining
// marks, an emoji ZWJ sequence, a flag).  Word motion stops at the UAX #29
// word segments that hold a letter, digit or ideograph (wb_is_word).
//
// Actions (le_action; LE_* in guest/layout/lineedit.mlir):
//   LE_LEFT / LE_RIGHT            cursor over one cluster
//   LE_WORD_LEFT / LE_WORD_RIGHT  to the start of the word before / the end
//                                 of the word after the cursor
//   LE_HOME / LE_END              start / end of the line
//   LE_BACKSPACE / LE_DELETE      remove the cluster before / at the cursor
//   LE_DELETE_WORD_BACK           remove back to the start of the word
//                                 before the cursor
//   LE_KILL_LINE                  empty the line
//   LE_HIST_PREV / LE_HIST_NEXT   older / newer history line, past the
//                                 newest an empty line (cursor at the end)
//   LE_SUBMIT                     the line is complete (1)
//   LE_CANCEL                     the line is dropped (2): empty, history
//                                 browsing left
//   LE_COMPLETE                   completion requested (3); the caller
//                                 inserts what it completes (le_insert)
// An action at a limit (left at the start, history past the oldest) does
// nothing.  A failed edit leaves the line unchanged and rings the bell
// (echo).
//
// Serial console (le_feed, one byte per call):
//   printable ASCII, UTF-8 sequences (collected until complete, then
//                          inserted whole; a broken sequence is dropped)
//                          insert at the cursor
//   BS (0x08), DEL         LE_BACKSPACE
//   ESC [ 3 ~              LE_DELETE
//   ESC [ D / C, ESC O D / C           LE_LEFT / LE_RIGHT
//   ESC [ 1 ; 5 D / C, ESC b / ESC f   LE_WORD_LEFT / LE_WORD_RIGHT
//   ESC [ H / F, ESC [ 1 ~ / 4 ~ (7 ~ / 8 ~), Ctrl-A / Ctrl-E
//                          LE_HOME / LE_END
//   Ctrl-W                 LE_DELETE_WORD_BACK
//   ESC [ A / B (or ESC O A / B)   LE_HIST_PREV / LE_HIST_NEXT
//   Ctrl-U                 LE_KILL_LINE
//   Ctrl-C                 LE_CANCEL (echo "^C")
//   Tab                    LE_COMPLETE
//   CR, LF, CR LF          LE_SUBMIT (LF right after CR is ignored)
// Other control bytes and CSI sequences (parameters and final byte) are
// ignored.  A failed edit returns 0 after its bell, so the console keeps
// reading the line.
//
// Echo (only with a sink: the serial console; le_create(null, ..) for an
// on-screen editor does no terminal work at all): ESC [ n D / C to move by
// terminal columns, ESC [ K to clear to the end of the line, BEL for a
// failed edit; each call's echo is handed to the sink in one call
// (256-byte pieces).  A cluster is as wide as its widest code point, 2
// for East Asian Wide and Fullwidth (UAX #11, ucd_props EA), 0 for
// nonspacing and enclosing marks and format characters (General_Category
// Mn, Me, Cf), 1 otherwise.  Every edit is one replace(from, to, bytes):
// the terminal cursor moves to `from` (columns of the old text), the text
// changes, the text after `from` is rewritten and the cursor moved back.
//
// Editor: layout.struct @lineedit (guest/layout/lineedit.mlir).  A linear
// copy of the line (@text, at least as large as the line: an edit first
// makes room for its result, so it fails before it changes anything) is
// refreshed only after the line changed, so segmentation, rendering and
// echo share one copy per edit.
//
// API (errors negative errno):
//   le_create(sink, ctx) -> editor | null    sink may be null (no echo)
//   le_destroy(le)
//   le_action(le, action) -> 0 editing | 1 line complete | 2 line
//       cancelled | 3 completion requested | -EINVAL (no such action) |
//       -ENOMEM (no room for a recalled line; unchanged)
//   le_feed(le, byte) -> 0 | 1 | 2 | 3 as le_action
//   le_insert(le, p, n) -> 0 | -E2BIG | -ENOMEM   text at the cursor
//   le_len(le), le_cursor(le)   length and cursor (a byte offset at a
//       cluster boundary)
//   le_text(le) -> the line's bytes [0, le_len), valid until the next
//       edit (a renderer draws the line and the caret from it)
//   le_line(le, out, cap) -> length of the current line (-1 if over cap)
//   le_redraw(le)          echo the whole line, cursor placed (after a prompt)
//   le_reset(le)           empty line, leave history browsing
//   le_hist_add(le, p, n) -> 1 added | 0 (empty, or the newest again)
//       call after le_reset: a dropped entry may be the one the line held
//   le_history(le, k, out, cap) -> length of the k-th newest entry | -1
// Costs: an edit or a cursor move O(pieces + line) (segmentation and the
// echo work on the linear copy, refreshed once per edit); history recall
// O(1) plus its echo; le_text O(line) after an edit, else O(1).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @pt_create() -> !llvm.ptr
  llvm.func @pt_destroy(!llvm.ptr)
  llvm.func @pt_clear(!llvm.ptr)
  llvm.func @pt_load(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @pt_len(!llvm.ptr) -> i64
  llvm.func @pt_insert(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @pt_delete(!llvm.ptr, i64, i64) -> i64
  llvm.func @pt_copy(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @gc_next(!llvm.ptr, i64, i64) -> i64
  func.func private @gc_prev(!llvm.ptr, i64, i64) -> i64
  func.func private @wb_next(!llvm.ptr, i64, i64) -> i64
  func.func private @wb_prev(!llvm.ptr, i64, i64) -> i64
  func.func private @wb_is_word(!llvm.ptr, i64, i64, i64) -> i1
  func.func private @utf8_next(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @ucd_props(i64) -> i64

  //===-- echo ---------------------------------------------------------------===//

  func.func private @out_flush(%le: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %n = layout.load %le, @lineedit::@echo_len : !llvm.ptr -> i64
    %fn = layout.load %le, @lineedit::@sink : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %hasfn = llvm.icmp "ne" %fn, %null : !llvm.ptr
    %some = arith.cmpi ne, %n, %c0 : i64
    %go = arith.andi %hasfn, %some : i1
    scf.if %go {
      %ctx = layout.load %le, @lineedit::@sink_ctx : !llvm.ptr -> !llvm.ptr
      %buf = layout.addr %le, @lineedit::@echo : !llvm.ptr
      llvm.call %fn(%ctx, %buf, %n) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    layout.store %c0, %le, @lineedit::@echo_len : i64, !llvm.ptr
    return
  }

  // The editor echoes (it has a sink: the serial console).
  func.func private @echoing(%le: !llvm.ptr) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %fn = layout.load %le, @lineedit::@sink : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %fn, %null : !llvm.ptr
    return %has : i1
  }

  func.func private @out_byte(%le: !llvm.ptr, %c: i8) {
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %echo = func.call @echoing(%le) : (!llvm.ptr) -> i1
    scf.if %echo {
      %n0 = layout.load %le, @lineedit::@echo_len : !llvm.ptr -> i64
      %full = arith.cmpi uge, %n0, %c256 : i64
      scf.if %full {
        func.call @out_flush(%le) : (!llvm.ptr) -> ()
      }
      %n = layout.load %le, @lineedit::@echo_len : !llvm.ptr -> i64
      %p = layout.addr %le, @lineedit::@echo[%n] : !llvm.ptr
      llvm.store %c, %p : i8, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %le, @lineedit::@echo_len : i64, !llvm.ptr
    }
    return
  }

  func.func private @out_bytes(%le: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c = llvm.load %q : !llvm.ptr -> i8
      func.call @out_byte(%le, %c) : (!llvm.ptr, i8) -> ()
    }
    return
  }

  // ESC [ n letter, for n >= 1.
  func.func private @out_csi(%le: !llvm.ptr, %n: i64, %letter: i8) {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %esc = arith.constant 27 : i8
    %lb = arith.constant 91 : i8
    %any = arith.cmpi sgt, %n, %c0 : i64
    scf.if %any {
      %d = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
      %k = llvm.call @fmt_u64(%d, %c24, %n, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
      func.call @out_byte(%le, %esc) : (!llvm.ptr, i8) -> ()
      func.call @out_byte(%le, %lb) : (!llvm.ptr, i8) -> ()
      func.call @out_bytes(%le, %d, %k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @out_byte(%le, %letter) : (!llvm.ptr, i8) -> ()
    }
    return
  }

  func.func private @out_clear(%le: !llvm.ptr) {
    %esc = arith.constant 27 : i8
    %lb = arith.constant 91 : i8
    %k = arith.constant 75 : i8
    func.call @out_byte(%le, %esc) : (!llvm.ptr, i8) -> ()
    func.call @out_byte(%le, %lb) : (!llvm.ptr, i8) -> ()
    func.call @out_byte(%le, %k) : (!llvm.ptr, i8) -> ()
    return
  }

  //===-- text -----------------------------------------------------------------===//

  func.func private @len(%le: !llvm.ptr) -> i64 {
    %pt = layout.load %le, @lineedit::@pt : !llvm.ptr -> !llvm.ptr
    %n = llvm.call @pt_len(%pt) : (!llvm.ptr) -> i64
    return %n : i64
  }

  // The line changed: the linear copy is stale.
  func.func private @dirty(%le: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %le, @lineedit::@text_ok : i64, !llvm.ptr
    return
  }

  // Makes the linear copy hold a line of n bytes (at least doubling it);
  // false when memory is out (the old copy stays).
  func.func private @reserve(%le: !llvm.ptr, %n: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cap = layout.load %le, @lineedit::@text_cap : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %n, %cap : i64
    %r = scf.if %fits -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %dbl = arith.muli %cap, %c2 : i64
      %want = arith.maxui %n, %dbl : i64
      %nb = llvm.call @alloc(%want) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %nb, %null : !llvm.ptr
      scf.if %ok {
        %old = layout.load %le, @lineedit::@text : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%old) : (!llvm.ptr) -> ()
        layout.store %nb, %le, @lineedit::@text : !llvm.ptr, !llvm.ptr
        layout.store %want, %le, @lineedit::@text_cap : i64, !llvm.ptr
        func.call @dirty(%le) : (!llvm.ptr) -> ()
      }
      scf.yield %ok : i1
    }
    return %r : i1
  }

  // The whole line as linear bytes (copied when the line changed since
  // the last copy; the copy is large enough, see reserve).
  func.func private @whole(%le: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %b = layout.load %le, @lineedit::@text : !llvm.ptr -> !llvm.ptr
    %ok = layout.load %le, @lineedit::@text_ok : !llvm.ptr -> i64
    %stale = arith.cmpi eq, %ok, %c0 : i64
    scf.if %stale {
      %n = func.call @len(%le) : (!llvm.ptr) -> i64
      %pt = layout.load %le, @lineedit::@pt : !llvm.ptr -> !llvm.ptr
      %k = llvm.call @pt_copy(%pt, %c0, %n, %b) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      layout.store %c1, %le, @lineedit::@text_ok : i64, !llvm.ptr
    }
    return %b : !llvm.ptr
  }

  // Display width of the code point (UAX #11 East Asian Width, marks and
  // format characters zero).
  func.func private @cp_width(%cp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %rec = func.call @ucd_props(%cp) : (i64) -> i64
    %eas = layout.constant @UCD_EA_SHIFT
    %eam = layout.constant @UCD_EA_MASK
    %gcs = layout.constant @UCD_GC_SHIFT
    %gcm = layout.constant @UCD_GC_MASK
    %ea0 = arith.shrui %rec, %eas : i64
    %ea = arith.andi %ea0, %eam : i64
    %gc0 = arith.shrui %rec, %gcs : i64
    %gc = arith.andi %gc0, %gcm : i64
    %w = layout.constant @UCD_EA_W
    %f = layout.constant @UCD_EA_F
    %mn = layout.constant @UCD_GC_Mn
    %me = layout.constant @UCD_GC_Me
    %cf = layout.constant @UCD_GC_Cf
    %isw = arith.cmpi eq, %ea, %w : i64
    %isf = arith.cmpi eq, %ea, %f : i64
    %wide = arith.ori %isw, %isf : i1
    %ismn = arith.cmpi eq, %gc, %mn : i64
    %isme = arith.cmpi eq, %gc, %me : i64
    %iscf = arith.cmpi eq, %gc, %cf : i64
    %z0 = arith.ori %ismn, %isme : i1
    %zero = arith.ori %z0, %iscf : i1
    %n1 = arith.select %zero, %c0, %c1 : i64
    %r = arith.select %wide, %c2, %n1 : i64
    return %r : i64
  }

  // Terminal columns of line bytes [from, to) (cluster boundaries): each
  // cluster as wide as its widest code point.
  func.func private @cols(%le: !llvm.ptr, %from: i64, %to: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = func.call @len(%le) : (!llvm.ptr) -> i64
    %end = arith.minui %to, %n : i64
    %b = func.call @whole(%le) : (!llvm.ptr) -> !llvm.ptr
    %cpp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r:2 = scf.while (%p = %from, %w = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %p, %end : i64
      scf.condition(%more) %p, %w : i64, i64
    } do {
    ^bb0(%p2: i64, %w2: i64):
      %q = func.call @gc_next(%b, %n, %p2) : (!llvm.ptr, i64, i64) -> i64
      // The widest code point of the cluster [p2, q).
      %cw:2 = scf.while (%i = %p2, %m = %c0) : (i64, i64) -> (i64, i64) {
        %in = arith.cmpi ult, %i, %q : i64
        scf.condition(%in) %i, %m : i64, i64
      } do {
      ^bb0(%i2: i64, %m2: i64):
        %nx = func.call @utf8_next(%b, %n, %i2, %cpp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %cp = llvm.load %cpp : !llvm.ptr -> i64
        %x = func.call @cp_width(%cp) : (i64) -> i64
        %m3 = arith.maxui %m2, %x : i64
        scf.yield %nx, %m3 : i64, i64
      }
      %w3 = arith.addi %w2, %cw#1 : i64
      scf.yield %q, %w3 : i64, i64
    }
    return %r#1 : i64
  }

  // Start of the word segment before pos (over spaces and punctuation).
  func.func private @word_prev(%le: !llvm.ptr, %pos: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %n = func.call @len(%le) : (!llvm.ptr) -> i64
    %b = func.call @whole(%le) : (!llvm.ptr) -> !llvm.ptr
    %r = scf.while (%p = %pos) : (i64) -> i64 {
      %more = arith.cmpi ugt, %p, %c0 : i64
      %go = scf.if %more -> (i1) {
        %q = func.call @wb_prev(%b, %n, %p) : (!llvm.ptr, i64, i64) -> i64
        %w = func.call @wb_is_word(%b, %n, %q, %p) : (!llvm.ptr, i64, i64, i64) -> i1
        %nw = arith.xori %w, %t : i1
        scf.yield %nw : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %p : i64
    } do {
    ^bb0(%p2: i64):
      %q = func.call @wb_prev(%b, %n, %p2) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %q : i64
    }
    // r is 0 or the end of a word segment: its start.
    %atend = arith.cmpi ugt, %r, %c0 : i64
    %s = scf.if %atend -> (i64) {
      %q = func.call @wb_prev(%b, %n, %r) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %q : i64
    } else {
      scf.yield %c0 : i64
    }
    return %s : i64
  }

  // End of the word segment after pos (over spaces and punctuation).
  func.func private @word_next(%le: !llvm.ptr, %pos: i64) -> i64 {
    %t = arith.constant true
    %n = func.call @len(%le) : (!llvm.ptr) -> i64
    %b = func.call @whole(%le) : (!llvm.ptr) -> !llvm.ptr
    %r = scf.while (%p = %pos) : (i64) -> i64 {
      %more = arith.cmpi ult, %p, %n : i64
      %go = scf.if %more -> (i1) {
        %q = func.call @wb_next(%b, %n, %p) : (!llvm.ptr, i64, i64) -> i64
        %w = func.call @wb_is_word(%b, %n, %p, %q) : (!llvm.ptr, i64, i64, i64) -> i1
        %nw = arith.xori %w, %t : i1
        scf.yield %nw : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %p : i64
    } do {
    ^bb0(%p2: i64):
      %q = func.call @wb_next(%b, %n, %p2) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %q : i64
    }
    %more = arith.cmpi ult, %r, %n : i64
    %e = scf.if %more -> (i64) {
      %q = func.call @wb_next(%b, %n, %r) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %q : i64
    } else {
      scf.yield %n : i64
    }
    return %e : i64
  }

  //===-- editing ------------------------------------------------------------===//

  // Moves the cursor (and the terminal's) to pos.
  func.func private @move(%le: !llvm.ptr, %pos: i64) {
    %left = arith.constant 68 : i8
    %right = arith.constant 67 : i8
    %echo = func.call @echoing(%le) : (!llvm.ptr) -> i1
    scf.if %echo {
      %cur = layout.load %le, @lineedit::@cur : !llvm.ptr -> i64
      %back = arith.cmpi ult, %pos, %cur : i64
      scf.if %back {
        %w = func.call @cols(%le, %pos, %cur) : (!llvm.ptr, i64, i64) -> i64
        func.call @out_csi(%le, %w, %left) : (!llvm.ptr, i64, i8) -> ()
      } else {
        %w = func.call @cols(%le, %cur, %pos) : (!llvm.ptr, i64, i64) -> i64
        func.call @out_csi(%le, %w, %right) : (!llvm.ptr, i64, i8) -> ()
      }
    }
    layout.store %pos, %le, @lineedit::@cur : i64, !llvm.ptr
    return
  }

  // After the line changed from `from` on (the terminal cursor at from):
  // rewrites the tail, clears what is left of the old one, and puts the
  // cursor at `cur`.
  func.func private @retail(%le: !llvm.ptr, %from: i64, %cur: i64, %clear: i1) {
    %left = arith.constant 68 : i8
    %echo = func.call @echoing(%le) : (!llvm.ptr) -> i1
    scf.if %echo {
      %n = func.call @len(%le) : (!llvm.ptr) -> i64
      %b = func.call @whole(%le) : (!llvm.ptr) -> !llvm.ptr
      %t = llvm.getelementptr %b[%from] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k = arith.subi %n, %from : i64
      func.call @out_bytes(%le, %t, %k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.if %clear {
        func.call @out_clear(%le) : (!llvm.ptr) -> ()
      }
      %w = func.call @cols(%le, %cur, %n) : (!llvm.ptr, i64, i64) -> i64
      func.call @out_csi(%le, %w, %left) : (!llvm.ptr, i64, i8) -> ()
    }
    layout.store %cur, %le, @lineedit::@cur : i64, !llvm.ptr
    return
  }

  // A failed edit: the bell.
  func.func private @bell(%le: !llvm.ptr) {
    %bel = arith.constant 7 : i8
    func.call @out_byte(%le, %bel) : (!llvm.ptr, i8) -> ()
    return
  }

  // Replaces line bytes [from, to) (from <= cursor) with p[0, n); the
  // cursor ends after the new bytes.  -E2BIG past LE_MAX, -ENOMEM without
  // room for the linear copy, or a piece table error; the line is
  // unchanged then (a bell).
  func.func private @replace(%le: !llvm.ptr, %from: i64, %to: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %e2big = arith.constant -7 : i64
    %enomem = arith.constant -12 : i64
    %max = layout.constant @LE_MAX
    %pt = layout.load %le, @lineedit::@pt : !llvm.ptr -> !llvm.ptr
    %len = func.call @len(%le) : (!llvm.ptr) -> i64
    %cut = arith.subi %to, %from : i64
    %keep = arith.subi %len, %cut : i64
    %after = arith.addi %keep, %n : i64
    %big = arith.cmpi ugt, %after, %max : i64
    cf.cond_br %big, ^fail(%e2big : i64), ^room
  ^room:
    %ok = func.call @reserve(%le, %after) : (!llvm.ptr, i64) -> i1
    cf.cond_br %ok, ^del, ^fail(%enomem : i64)
  ^del:
    // The terminal cursor goes to `from` while the columns before the edit
    // are still those of the old text.
    func.call @move(%le, %from) : (!llvm.ptr, i64) -> ()
    %d = llvm.call @pt_delete(%pt, %from, %cut) : (!llvm.ptr, i64, i64) -> i64
    func.call @dirty(%le) : (!llvm.ptr) -> ()
    %dbad = arith.cmpi ne, %d, %c0 : i64
    cf.cond_br %dbad, ^fail(%d : i64), ^ins
  ^ins:
    %i = llvm.call @pt_insert(%pt, %from, %p, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ibad = arith.cmpi ne, %i, %c0 : i64
    cf.cond_br %ibad, ^fail(%i : i64), ^echo
  ^echo:
    %cur = arith.addi %from, %n : i64
    %clear = arith.cmpi ugt, %cut, %c0 : i64
    func.call @retail(%le, %from, %cur, %clear) : (!llvm.ptr, i64, i64, i1) -> ()
    cf.br ^ret(%c0 : i64)
  ^fail(%e: i64):
    func.call @bell(%le) : (!llvm.ptr) -> ()
    cf.br ^ret(%e : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func private @delete_range(%le: !llvm.ptr, %from: i64, %to: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %some = arith.cmpi ult, %from, %to : i64
    %r = scf.if %some -> (i64) {
      %x = func.call @replace(%le, %from, %to, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Replaces the line with src[0, n) (held by reference, see le_hist_add)
  // and puts the cursor at its end; -ENOMEM (a bell) leaves it unchanged.
  func.func private @set_line(%le: !llvm.ptr, %src: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %t = arith.constant true
    %ok = func.call @reserve(%le, %n) : (!llvm.ptr, i64) -> i1
    %r = scf.if %ok -> (i64) {
      func.call @move(%le, %c0) : (!llvm.ptr, i64) -> ()
      %pt = layout.load %le, @lineedit::@pt : !llvm.ptr -> !llvm.ptr
      llvm.call @pt_load(%pt, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @dirty(%le) : (!llvm.ptr) -> ()
      %now = func.call @len(%le) : (!llvm.ptr) -> i64
      func.call @retail(%le, %c0, %now, %t) : (!llvm.ptr, i64, i64, i1) -> ()
      scf.yield %c0 : i64
    } else {
      func.call @bell(%le) : (!llvm.ptr) -> ()
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  //===-- history --------------------------------------------------------------===//

  // Ring slot of the k-th newest entry (k < count).
  func.func private @hist_slot(%le: !llvm.ptr, %k: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %ring = layout.constant @LE_HIST
    %mask = arith.subi %ring, %c1 : i64
    %next = layout.load %le, @lineedit::@hist_next : !llvm.ptr -> i64
    %a = arith.addi %next, %mask : i64
    %b = arith.subi %a, %k : i64
    %s = arith.andi %b, %mask : i64
    return %s : i64
  }

  func.func @le_hist_add(%le: !llvm.ptr, %src: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ring = layout.constant @LE_HIST
    %mask = arith.subi %ring, %c1 : i64
    %z32 = arith.constant 0 : i32
    %count = layout.load %le, @lineedit::@hist_count : !llvm.ptr -> i64
    %has = arith.cmpi ne, %count, %c0 : i64
    // Skip a repeat of the newest entry.
    %dup = scf.if %has -> (i1) {
      %s0 = func.call @hist_slot(%le, %c0) : (!llvm.ptr, i64) -> i64
      %e = layout.addr %le, @lineedit::@hist[%s0] : !llvm.ptr
      %ep = layout.load %e, @lineedit_hist::@ptr : !llvm.ptr -> !llvm.ptr
      %el = layout.load %e, @lineedit_hist::@len : !llvm.ptr -> i64
      %samelen = arith.cmpi eq, %el, %n : i64
      %same = scf.if %samelen -> (i1) {
        %m = llvm.call @memcmp(%ep, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %m, %z32 : i32
        scf.yield %eq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.yield %same : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %empty = arith.cmpi eq, %n, %c0 : i64
    %skip = arith.ori %dup, %empty : i1
    %r = scf.if %skip -> (i64) {
      scf.yield %c0 : i64
    } else {
      %copy = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %ok = llvm.icmp "ne" %copy, %null : !llvm.ptr
      %r2 = scf.if %ok -> (i64) {
        %m = llvm.call @memcpy(%copy, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %next = layout.load %le, @lineedit::@hist_next : !llvm.ptr -> i64
        %e = layout.addr %le, @lineedit::@hist[%next] : !llvm.ptr
        %full = arith.cmpi eq, %count, %ring : i64
        scf.if %full {
          %old = layout.load %e, @lineedit_hist::@ptr : !llvm.ptr -> !llvm.ptr
          llvm.call @free(%old) : (!llvm.ptr) -> ()
        }
        layout.store %copy, %e, @lineedit_hist::@ptr : !llvm.ptr, !llvm.ptr
        layout.store %n, %e, @lineedit_hist::@len : i64, !llvm.ptr
        %n1 = arith.addi %next, %c1 : i64
        %n2 = arith.andi %n1, %mask : i64
        layout.store %n2, %le, @lineedit::@hist_next : i64, !llvm.ptr
        %cnt1 = arith.addi %count, %c1 : i64
        %cnt2 = arith.minui %cnt1, %ring : i64
        layout.store %cnt2, %le, @lineedit::@hist_count : i64, !llvm.ptr
        scf.yield %c1 : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Shows history position pos (0 = an empty line); the position changes
  // only when the line could be shown.
  func.func private @show_hist(%le: !llvm.ptr, %pos: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %none = arith.cmpi eq, %pos, %c0 : i64
    %r = scf.if %none -> (i64) {
      %x = func.call @set_line(%le, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %k = arith.subi %pos, %c1 : i64
      %slot = func.call @hist_slot(%le, %k) : (!llvm.ptr, i64) -> i64
      %e = layout.addr %le, @lineedit::@hist[%slot] : !llvm.ptr
      %ep = layout.load %e, @lineedit_hist::@ptr : !llvm.ptr -> !llvm.ptr
      %el = layout.load %e, @lineedit_hist::@len : !llvm.ptr -> i64
      %x = func.call @set_line(%le, %ep, %el) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      layout.store %pos, %le, @lineedit::@hist_pos : i64, !llvm.ptr
    }
    return %r : i64
  }

  func.func private @hist_older(%le: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pos = layout.load %le, @lineedit::@hist_pos : !llvm.ptr -> i64
    %count = layout.load %le, @lineedit::@hist_count : !llvm.ptr -> i64
    %can = arith.cmpi ult, %pos, %count : i64
    %r = scf.if %can -> (i64) {
      %p1 = arith.addi %pos, %c1 : i64
      %x = func.call @show_hist(%le, %p1) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func private @hist_newer(%le: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pos = layout.load %le, @lineedit::@hist_pos : !llvm.ptr -> i64
    %can = arith.cmpi ugt, %pos, %c0 : i64
    %r = scf.if %can -> (i64) {
      %p1 = arith.subi %pos, %c1 : i64
      %x = func.call @show_hist(%le, %p1) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  //===-- actions ---------------------------------------------------------------===//

  // The cluster boundary after / before the cursor.
  func.func private @next_b(%le: !llvm.ptr) -> i64 {
    %cur = layout.load %le, @lineedit::@cur : !llvm.ptr -> i64
    %n = func.call @len(%le) : (!llvm.ptr) -> i64
    %b = func.call @whole(%le) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @gc_next(%b, %n, %cur) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }
  func.func private @prev_b(%le: !llvm.ptr) -> i64 {
    %cur = layout.load %le, @lineedit::@cur : !llvm.ptr -> i64
    %n = func.call @len(%le) : (!llvm.ptr) -> i64
    %b = func.call @whole(%le) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @gc_prev(%b, %n, %cur) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // Applies action a; the le_action result.
  func.func private @act(%le: !llvm.ptr, %a: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lf = arith.constant 10 : i8
    %cur = layout.load %le, @lineedit::@cur : !llvm.ptr -> i64
    %k_left = layout.constant @LE_LEFT
    %k_right = layout.constant @LE_RIGHT
    %k_wleft = layout.constant @LE_WORD_LEFT
    %k_wright = layout.constant @LE_WORD_RIGHT
    %k_home = layout.constant @LE_HOME
    %k_end = layout.constant @LE_END
    %k_bs = layout.constant @LE_BACKSPACE
    %k_del = layout.constant @LE_DELETE
    %k_wdel = layout.constant @LE_DELETE_WORD_BACK
    %k_kill = layout.constant @LE_KILL_LINE
    %k_older = layout.constant @LE_HIST_PREV
    %k_newer = layout.constant @LE_HIST_NEXT
    %k_submit = layout.constant @LE_SUBMIT
    %k_cancel = layout.constant @LE_CANCEL
    %k_complete = layout.constant @LE_COMPLETE
    cf.br ^t_left
  ^t_left:
    %is_left = arith.cmpi eq, %a, %k_left : i64
    cf.cond_br %is_left, ^left, ^t_right
  ^t_right:
    %is_right = arith.cmpi eq, %a, %k_right : i64
    cf.cond_br %is_right, ^right, ^t_wleft
  ^t_wleft:
    %is_wleft = arith.cmpi eq, %a, %k_wleft : i64
    cf.cond_br %is_wleft, ^wleft, ^t_wright
  ^t_wright:
    %is_wright = arith.cmpi eq, %a, %k_wright : i64
    cf.cond_br %is_wright, ^wright, ^t_home
  ^t_home:
    %is_home = arith.cmpi eq, %a, %k_home : i64
    cf.cond_br %is_home, ^home, ^t_end
  ^t_end:
    %is_end = arith.cmpi eq, %a, %k_end : i64
    cf.cond_br %is_end, ^end, ^t_bs
  ^t_bs:
    %is_bs = arith.cmpi eq, %a, %k_bs : i64
    cf.cond_br %is_bs, ^bs, ^t_del
  ^t_del:
    %is_del = arith.cmpi eq, %a, %k_del : i64
    cf.cond_br %is_del, ^del, ^t_wdel
  ^t_wdel:
    %is_wdel = arith.cmpi eq, %a, %k_wdel : i64
    cf.cond_br %is_wdel, ^wdel, ^t_kill
  ^t_kill:
    %is_kill = arith.cmpi eq, %a, %k_kill : i64
    cf.cond_br %is_kill, ^kill, ^t_older
  ^t_older:
    %is_older = arith.cmpi eq, %a, %k_older : i64
    cf.cond_br %is_older, ^older, ^t_newer
  ^t_newer:
    %is_newer = arith.cmpi eq, %a, %k_newer : i64
    cf.cond_br %is_newer, ^newer, ^t_submit
  ^t_submit:
    %is_submit = arith.cmpi eq, %a, %k_submit : i64
    cf.cond_br %is_submit, ^submit, ^t_cancel
  ^t_cancel:
    %is_cancel = arith.cmpi eq, %a, %k_cancel : i64
    cf.cond_br %is_cancel, ^cancel, ^t_complete
  ^t_complete:
    %is_complete = arith.cmpi eq, %a, %k_complete : i64
    cf.cond_br %is_complete, ^complete, ^bad
  ^left:
    %p_left = func.call @prev_b(%le) : (!llvm.ptr) -> i64
    func.call @move(%le, %p_left) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^right:
    %p_right = func.call @next_b(%le) : (!llvm.ptr) -> i64
    func.call @move(%le, %p_right) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^wleft:
    %p_wleft = func.call @word_prev(%le, %cur) : (!llvm.ptr, i64) -> i64
    func.call @move(%le, %p_wleft) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^wright:
    %p_wright = func.call @word_next(%le, %cur) : (!llvm.ptr, i64) -> i64
    func.call @move(%le, %p_wright) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^home:
    func.call @move(%le, %c0) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^end:
    %n_end = func.call @len(%le) : (!llvm.ptr) -> i64
    func.call @move(%le, %n_end) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^bs:
    %p_bs = func.call @prev_b(%le) : (!llvm.ptr) -> i64
    %x_bs = func.call @delete_range(%le, %p_bs, %cur) : (!llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%x_bs : i64)
  ^del:
    %q_del = func.call @next_b(%le) : (!llvm.ptr) -> i64
    %x_del = func.call @delete_range(%le, %cur, %q_del) : (!llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%x_del : i64)
  ^wdel:
    %p_wdel = func.call @word_prev(%le, %cur) : (!llvm.ptr, i64) -> i64
    %x_wdel = func.call @delete_range(%le, %p_wdel, %cur) : (!llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%x_wdel : i64)
  ^kill:
    %x_kill = func.call @set_line(%le, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%x_kill : i64)
  ^older:
    %x_older = func.call @hist_older(%le) : (!llvm.ptr) -> i64
    cf.br ^ret(%x_older : i64)
  ^newer:
    %x_newer = func.call @hist_newer(%le) : (!llvm.ptr) -> i64
    cf.br ^ret(%x_newer : i64)
  ^submit:
    func.call @out_byte(%le, %lf) : (!llvm.ptr, i8) -> ()
    layout.store %c0, %le, @lineedit::@hist_pos : i64, !llvm.ptr
    cf.br ^ret(%c1 : i64)
  ^cancel:
    %caret_cancel = arith.constant 94 : i8
    %cc_cancel = arith.constant 67 : i8
    func.call @out_byte(%le, %caret_cancel) : (!llvm.ptr, i8) -> ()
    func.call @out_byte(%le, %cc_cancel) : (!llvm.ptr, i8) -> ()
    func.call @out_byte(%le, %lf) : (!llvm.ptr, i8) -> ()
    func.call @le_reset(%le) : (!llvm.ptr) -> ()
    cf.br ^ret(%c2 : i64)
  ^complete:
    cf.br ^ret(%c3 : i64)
  ^bad:
    cf.br ^ret(%einval : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @le_action(%le: !llvm.ptr, %a: i64) -> i64 {
    %r = func.call @act(%le, %a) : (!llvm.ptr, i64) -> i64
    func.call @out_flush(%le) : (!llvm.ptr) -> ()
    return %r : i64
  }

  //===-- API -------------------------------------------------------------------===//

  func.func @le_create(%sink: !llvm.ptr, %ctx: !llvm.ptr) -> !llvm.ptr {
    %size = layout.size @lineedit
    %first = arith.constant 256 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %le = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %le, %null : !llvm.ptr
    %r = scf.if %ok -> (!llvm.ptr) {
      %pt = llvm.call @pt_create() : () -> !llvm.ptr
      %text = llvm.call @alloc(%first) : (i64) -> !llvm.ptr
      %ptok = llvm.icmp "ne" %pt, %null : !llvm.ptr
      %tok = llvm.icmp "ne" %text, %null : !llvm.ptr
      %both = arith.andi %ptok, %tok : i1
      %r2 = scf.if %both -> (!llvm.ptr) {
        layout.store %pt, %le, @lineedit::@pt : !llvm.ptr, !llvm.ptr
        layout.store %text, %le, @lineedit::@text : !llvm.ptr, !llvm.ptr
        layout.store %first, %le, @lineedit::@text_cap : i64, !llvm.ptr
        layout.store %sink, %le, @lineedit::@sink : !llvm.ptr, !llvm.ptr
        layout.store %ctx, %le, @lineedit::@sink_ctx : !llvm.ptr, !llvm.ptr
        scf.yield %le : !llvm.ptr
      } else {
        scf.if %ptok {
          llvm.call @pt_destroy(%pt) : (!llvm.ptr) -> ()
        }
        llvm.call @free(%text) : (!llvm.ptr) -> ()
        llvm.call @free(%le) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %r2 : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @le_destroy(%le: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %count = layout.load %le, @lineedit::@hist_count : !llvm.ptr -> i64
    scf.for %k = %c0 to %count step %c1 : i64 {
      %s = func.call @hist_slot(%le, %k) : (!llvm.ptr, i64) -> i64
      %e = layout.addr %le, @lineedit::@hist[%s] : !llvm.ptr
      %p = layout.load %e, @lineedit_hist::@ptr : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    %pt = layout.load %le, @lineedit::@pt : !llvm.ptr -> !llvm.ptr
    llvm.call @pt_destroy(%pt) : (!llvm.ptr) -> ()
    %t = layout.load %le, @lineedit::@text : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    llvm.call @free(%le) : (!llvm.ptr) -> ()
    return
  }

  func.func @le_len(%le: !llvm.ptr) -> i64 {
    %n = func.call @len(%le) : (!llvm.ptr) -> i64
    return %n : i64
  }

  func.func @le_cursor(%le: !llvm.ptr) -> i64 {
    %c = layout.load %le, @lineedit::@cur : !llvm.ptr -> i64
    return %c : i64
  }

  func.func @le_text(%le: !llvm.ptr) -> !llvm.ptr {
    %b = func.call @whole(%le) : (!llvm.ptr) -> !llvm.ptr
    return %b : !llvm.ptr
  }

  func.func @le_line(%le: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %n = func.call @len(%le) : (!llvm.ptr) -> i64
    %fits = arith.cmpi ule, %n, %cap : i64
    %r = scf.if %fits -> (i64) {
      %pt = layout.load %le, @lineedit::@pt : !llvm.ptr -> !llvm.ptr
      %k = llvm.call @pt_copy(%pt, %c0, %n, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %k : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // Text at the cursor (lineedit's one insertion path).
  func.func private @insert(%le: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %cur = layout.load %le, @lineedit::@cur : !llvm.ptr -> i64
    %r = func.call @replace(%le, %cur, %cur, %p, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @le_insert(%le: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %r = func.call @insert(%le, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @out_flush(%le) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @le_redraw(%le: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %f = arith.constant false
    %cur = layout.load %le, @lineedit::@cur : !llvm.ptr -> i64
    func.call @retail(%le, %c0, %cur, %f) : (!llvm.ptr, i64, i64, i1) -> ()
    func.call @out_flush(%le) : (!llvm.ptr) -> ()
    return
  }

  func.func @le_reset(%le: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %pt = layout.load %le, @lineedit::@pt : !llvm.ptr -> !llvm.ptr
    llvm.call @pt_clear(%pt) : (!llvm.ptr) -> ()
    func.call @dirty(%le) : (!llvm.ptr) -> ()
    layout.store %c0, %le, @lineedit::@cur : i64, !llvm.ptr
    layout.store %c0, %le, @lineedit::@esc : i64, !llvm.ptr
    layout.store %c0, %le, @lineedit::@hist_pos : i64, !llvm.ptr
    return
  }

  func.func @le_history(%le: !llvm.ptr, %k: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %count = layout.load %le, @lineedit::@hist_count : !llvm.ptr -> i64
    %in = arith.cmpi ult, %k, %count : i64
    %r = scf.if %in -> (i64) {
      %s = func.call @hist_slot(%le, %k) : (!llvm.ptr, i64) -> i64
      %e = layout.addr %le, @lineedit::@hist[%s] : !llvm.ptr
      %p = layout.load %e, @lineedit_hist::@ptr : !llvm.ptr -> !llvm.ptr
      %n = layout.load %e, @lineedit_hist::@len : !llvm.ptr -> i64
      %fits = arith.cmpi ule, %n, %cap : i64
      %r2 = scf.if %fits -> (i64) {
        %m = llvm.call @memcpy(%out, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %n : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }


  //===-- serial console: bytes to actions -------------------------------------===//

  // Byte of an escape sequence (state 1 or 2); the action it completes, 0
  // for none.
  func.func private @feed_escape(%le: !llvm.ptr, %st: i64, %c: i8) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %lb = arith.constant 91 : i8
    %oo = arith.constant 79 : i8
    %kb = arith.constant 98 : i8
    %kf = arith.constant 102 : i8
    %lo = arith.constant 64 : i8
    %hi = arith.constant 126 : i8
    %d0 = arith.constant 48 : i8
    %d9 = arith.constant 57 : i8
    %semi = arith.constant 59 : i8
    %a_left = layout.constant @LE_LEFT
    %a_right = layout.constant @LE_RIGHT
    %a_wleft = layout.constant @LE_WORD_LEFT
    %a_wright = layout.constant @LE_WORD_RIGHT
    %a_home = layout.constant @LE_HOME
    %a_end = layout.constant @LE_END
    %a_del = layout.constant @LE_DELETE
    %a_prev = layout.constant @LE_HIST_PREV
    %a_next = layout.constant @LE_HIST_NEXT
    %intro = arith.cmpi eq, %st, %c1 : i64
    cf.cond_br %intro, ^intro, ^body
  ^intro:
    // ESC [ / ESC O open a sequence; ESC b / ESC f move by words.
    %isl = arith.cmpi eq, %c, %lb : i8
    %iso = arith.cmpi eq, %c, %oo : i8
    %seq = arith.ori %isl, %iso : i1
    %ns = arith.select %seq, %c2, %c0 : i64
    layout.store %ns, %le, @lineedit::@esc : i64, !llvm.ptr
    layout.store %c0, %le, @lineedit::@p1 : i64, !llvm.ptr
    layout.store %c0, %le, @lineedit::@p2 : i64, !llvm.ptr
    layout.store %c0, %le, @lineedit::@semi : i64, !llvm.ptr
    %isb = arith.cmpi eq, %c, %kb : i8
    %isf = arith.cmpi eq, %c, %kf : i8
    %wf = arith.select %isf, %a_wright, %c0 : i64
    %w = arith.select %isb, %a_wleft, %wf : i64
    cf.br ^ret(%w : i64)
  ^body:
    %dg0 = arith.cmpi uge, %c, %d0 : i8
    %dg1 = arith.cmpi ule, %c, %d9 : i8
    %digit = arith.andi %dg0, %dg1 : i1
    cf.cond_br %digit, ^digit, ^notdigit
  ^digit:
    %dv8 = arith.subi %c, %d0 : i8
    %dv = arith.extui %dv8 : i8 to i64
    %sm = layout.load %le, @lineedit::@semi : !llvm.ptr -> i64
    %second = arith.cmpi ne, %sm, %c0 : i64
    cf.cond_br %second, ^d2(%dv : i64), ^d1(%dv : i64)
  ^d1(%v1: i64):
    %a1 = layout.load %le, @lineedit::@p1 : !llvm.ptr -> i64
    %m1 = arith.muli %a1, %c10 : i64
    %s1 = arith.addi %m1, %v1 : i64
    layout.store %s1, %le, @lineedit::@p1 : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^d2(%v2: i64):
    %a2 = layout.load %le, @lineedit::@p2 : !llvm.ptr -> i64
    %m2 = arith.muli %a2, %c10 : i64
    %s2 = arith.addi %m2, %v2 : i64
    layout.store %s2, %le, @lineedit::@p2 : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^notdigit:
    %issemi = arith.cmpi eq, %c, %semi : i8
    scf.if %issemi {
      layout.store %c1, %le, @lineedit::@semi : i64, !llvm.ptr
    }
    // Other parameter and intermediate bytes (0x20..0x3F) keep the
    // sequence open; a final byte (0x40..0x7E) ends it.
    %f1 = arith.cmpi uge, %c, %lo : i8
    %f2 = arith.cmpi ule, %c, %hi : i8
    %final = arith.andi %f1, %f2 : i1
    cf.cond_br %final, ^final, ^ret(%c0 : i64)
  ^final:
    layout.store %c0, %le, @lineedit::@esc : i64, !llvm.ptr
    %p1 = layout.load %le, @lineedit::@p1 : !llvm.ptr -> i64
    %p2 = layout.load %le, @lineedit::@p2 : !llvm.ptr -> i64
    %ctl = arith.cmpi eq, %p2, %c5 : i64
    %ci = arith.extui %c : i8 to i64
    %ki = arith.index_cast %ci : i64 to index
    // Final bytes: A B C D (cursor keys), H F (home, end), ~ (VT keys:
    // parameter 1 / 7 home, 4 / 8 end, 3 delete).
    %act = scf.index_switch %ki -> i64
    case 65 {
      scf.yield %a_prev : i64
    }
    case 66 {
      scf.yield %a_next : i64
    }
    case 67 {
      %x = arith.select %ctl, %a_wright, %a_right : i64
      scf.yield %x : i64
    }
    case 68 {
      %x = arith.select %ctl, %a_wleft, %a_left : i64
      scf.yield %x : i64
    }
    case 72 {
      scf.yield %a_home : i64
    }
    case 70 {
      scf.yield %a_end : i64
    }
    case 126 {
      %home = arith.cmpi eq, %p1, %c1 : i64
      %home7 = arith.cmpi eq, %p1, %c7 : i64
      %ishome = arith.ori %home, %home7 : i1
      %end4 = arith.cmpi eq, %p1, %c4 : i64
      %end8 = arith.cmpi eq, %p1, %c8 : i64
      %isend = arith.ori %end4, %end8 : i1
      %isdel = arith.cmpi eq, %p1, %c3 : i64
      %x0 = arith.select %isdel, %a_del, %c0 : i64
      %x1 = arith.select %isend, %a_end, %x0 : i64
      %x2 = arith.select %ishome, %a_home, %x1 : i64
      scf.yield %x2 : i64
    }
    default {
      scf.yield %c0 : i64
    }
    cf.br ^ret(%act : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // A byte >= 0x80: a lead byte (C2..F4) starts a sequence of 2..4 bytes,
  // continuation bytes (80..BF) complete it, and the whole character is
  // inserted; a byte out of place drops the sequence (RFC 3629 lead
  // ranges; the segmenter decodes any remaining ill-formed input as
  // U+FFFD).  Returns the insertion's result (0 while collecting).
  func.func private @feed_utf8(%le: !llvm.ptr, %c: i8) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %b = arith.extui %c : i8 to i64
    %x80 = arith.constant 128 : i64
    %xbf = arith.constant 191 : i64
    %xc2 = arith.constant 194 : i64
    %xdf = arith.constant 223 : i64
    %xef = arith.constant 239 : i64
    %xf4 = arith.constant 244 : i64
    %cont0 = arith.cmpi uge, %b, %x80 : i64
    %cont1 = arith.cmpi ule, %b, %xbf : i64
    %cont = arith.andi %cont0, %cont1 : i1
    %lead0 = arith.cmpi uge, %b, %xc2 : i64
    %lead1 = arith.cmpi ule, %b, %xf4 : i64
    %lead = arith.andi %lead0, %lead1 : i1
    cf.cond_br %lead, ^start, ^more
  ^start:
    %two = arith.cmpi ule, %b, %xdf : i64
    %three = arith.cmpi ule, %b, %xef : i64
    %n0 = arith.select %three, %c3, %c4 : i64
    %need = arith.select %two, %c2, %n0 : i64
    %u0 = layout.addr %le, @lineedit::@utf[%c0] : !llvm.ptr
    llvm.store %c, %u0 : i8, !llvm.ptr
    layout.store %c1, %le, @lineedit::@utf_have : i64, !llvm.ptr
    layout.store %need, %le, @lineedit::@utf_need : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^more:
    %need2 = layout.load %le, @lineedit::@utf_need : !llvm.ptr -> i64
    %open = arith.cmpi ne, %need2, %c0 : i64
    %take = arith.andi %open, %cont : i1
    cf.cond_br %take, ^append, ^drop
  ^drop:
    layout.store %c0, %le, @lineedit::@utf_need : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^append:
    %have = layout.load %le, @lineedit::@utf_have : !llvm.ptr -> i64
    %up = layout.addr %le, @lineedit::@utf[%have] : !llvm.ptr
    llvm.store %c, %up : i8, !llvm.ptr
    %have1 = arith.addi %have, %c1 : i64
    layout.store %have1, %le, @lineedit::@utf_have : i64, !llvm.ptr
    %full = arith.cmpi eq, %have1, %need2 : i64
    cf.cond_br %full, ^insert, ^ret(%c0 : i64)
  ^insert:
    layout.store %c0, %le, @lineedit::@utf_need : i64, !llvm.ptr
    %ub = layout.addr %le, @lineedit::@utf : !llvm.ptr
    %r = func.call @insert(%le, %ub, %need2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // Byte outside an escape sequence; returns the le_action-style result.
  func.func private @feed_plain(%le: !llvm.ptr, %c: i8, %aftercr: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lf = arith.constant 10 : i8
    %cr = arith.constant 13 : i8
    %spc = arith.constant 32 : i8
    %tilde = arith.constant 126 : i8
    %isnl = arith.cmpi eq, %c, %lf : i8
    %iscr = arith.cmpi eq, %c, %cr : i8
    %crlf = arith.andi %isnl, %aftercr : i1
    cf.cond_br %crlf, ^ret(%c0 : i64), ^enter
  ^enter:
    %isenter = arith.ori %isnl, %iscr : i1
    cf.cond_br %isenter, ^line, ^print
  ^line:
    %submit = layout.constant @LE_SUBMIT
    %rs = func.call @act(%le, %submit) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%rs : i64)
  ^print:
    %high = arith.constant -128 : i8
    %isutf = arith.cmpi uge, %c, %high : i8
    cf.cond_br %isutf, ^utf, ^ascii
  ^utf:
    %ru = func.call @feed_utf8(%le, %c) : (!llvm.ptr, i8) -> i64
    cf.br ^ret(%ru : i64)
  ^ascii:
    // Any ASCII byte ends an unfinished UTF-8 sequence.
    layout.store %c0, %le, @lineedit::@utf_need : i64, !llvm.ptr
    %p1 = arith.cmpi uge, %c, %spc : i8
    %p2 = arith.cmpi ule, %c, %tilde : i8
    %printable = arith.andi %p1, %p2 : i1
    cf.cond_br %printable, ^insert, ^control
  ^insert:
    %b = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    llvm.store %c, %b : i8, !llvm.ptr
    %ri = func.call @insert(%le, %b, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%ri : i64)
  ^control:
    // Ctrl-A home, Ctrl-C cancel, Ctrl-E end, BS and DEL backspace, Tab
    // completion, Ctrl-U kill, Ctrl-W word back, ESC a sequence.
    %ci = arith.extui %c : i8 to i64
    %ki = arith.index_cast %ci : i64 to index
    %a_home = layout.constant @LE_HOME
    %a_cancel = layout.constant @LE_CANCEL
    %a_end = layout.constant @LE_END
    %a_bs = layout.constant @LE_BACKSPACE
    %a_complete = layout.constant @LE_COMPLETE
    %a_kill = layout.constant @LE_KILL_LINE
    %a_wdel = layout.constant @LE_DELETE_WORD_BACK
    %a = scf.index_switch %ki -> i64
    case 1 {
      scf.yield %a_home : i64
    }
    case 3 {
      scf.yield %a_cancel : i64
    }
    case 5 {
      scf.yield %a_end : i64
    }
    case 8 {
      scf.yield %a_bs : i64
    }
    case 9 {
      scf.yield %a_complete : i64
    }
    case 21 {
      scf.yield %a_kill : i64
    }
    case 23 {
      scf.yield %a_wdel : i64
    }
    case 27 {
      layout.store %c1, %le, @lineedit::@esc : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    case 127 {
      scf.yield %a_bs : i64
    }
    default {
      scf.yield %c0 : i64
    }
    %some = arith.cmpi ne, %a, %c0 : i64
    %rc = scf.if %some -> (i64) {
      %x = func.call @act(%le, %a) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    cf.br ^ret(%rc : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @le_feed(%le: !llvm.ptr, %byte: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cr = arith.constant 13 : i8
    %c = arith.trunci %byte : i64 to i8
    %st = layout.load %le, @lineedit::@esc : !llvm.ptr -> i64
    %crflag = layout.load %le, @lineedit::@after_cr : !llvm.ptr -> i64
    %aftercr = arith.cmpi ne, %crflag, %c0 : i64
    %iscr = arith.cmpi eq, %c, %cr : i8
    %nf = arith.extui %iscr : i1 to i64
    layout.store %nf, %le, @lineedit::@after_cr : i64, !llvm.ptr
    %inesc = arith.cmpi ne, %st, %c0 : i64
    %r = scf.if %inesc -> (i64) {
      %a = func.call @feed_escape(%le, %st, %c) : (!llvm.ptr, i64, i8) -> i64
      %some = arith.cmpi ne, %a, %c0 : i64
      %x = scf.if %some -> (i64) {
        %y = func.call @act(%le, %a) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      %v = func.call @feed_plain(%le, %c, %aftercr) : (!llvm.ptr, i8, i1) -> i64
      scf.yield %v : i64
    }
    func.call @out_flush(%le) : (!llvm.ptr) -> ()
    // A failed edit has rung the bell; the console keeps editing.
    %failed = arith.cmpi slt, %r, %c0 : i64
    %res = arith.select %failed, %c0, %r : i64
    return %res : i64
  }
}
