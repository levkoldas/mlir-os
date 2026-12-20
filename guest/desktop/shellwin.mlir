// The on-screen shell window (docs/DESIGN.md, docs/SPEC.md §17.6): the app
// "shell" (name "Shell", icon "prompt"), opened by Super + Return (the
// hub's default binding launches the app), the dock and the launcher.
// A native text surface, not a terminal: no VT grid, no escape
// sequences, no cursor addressing (docs/PRODUCT.md).  Each window owns a
// window session of the shell (apps/shell.mlir sh_session_new(
// SH_SESSION_WINDOW, pipe)): its plain-text output pipe, its line editor,
// its jobs and its history.
//
// Model: blocks.  The scrollback is a sequence of blocks, one per command
// line: the line as submitted (SHW_L_CMD, drawn with the prompt in the
// gutter), the command's output (SHW_L_OUT), and, when the status is not
// 0, a status line (SHW_L_STATUS: a TH_CRITICAL dot in the gutter and
// "exit <status>" in TH_CRITICAL; a healthy block shows nothing, the
// State Is Rare Rule).  Lines of background jobs' notices ("[n] Done
// ...", "[n] Exit ...", "[n] Stopped", "[n] Running", "[n] <line> &",
// apps/shjob.mlir) arrive whenever the job ends and are SHW_L_NOTICE, in
// TH_INK3.  This is the block model of Warp (a block groups a command,
// its output and its exit status as one unit, the status marked on a
// failing block; https://docs.warp.dev/terminal/blocks/), on a plain text
// surface: one column of text beside a gutter (the prompt "r0>" of a
// command line, a status dot), so a block's output sits under its
// command; the editable line is the last block's prompt.  Output is
// plain text: CR and other control bytes are dropped, a tab advances to
// the next multiple of SHW_TAB bytes (the window lays text out, it
// interprets no terminal controls).
//
// Storage: a bounded ring of bytes with a line index (@shw_ring), both
// powers of two: SHW_RING_BYTES of text and SHW_RING_LINES index entries
// {stream position of the first byte, length, kind}.  Line seq k is entry
// k mod SHW_RING_LINES; its bytes are at stream positions masked into the
// byte ring.  Appending a byte or a line is O(1) amortised: when the
// bytes or the entries are full the oldest line is dropped by advancing
// @first and @head, no copying (xterm.js's CircularList trimStart and
// Alacritty's grid Storage, a ring rotated by an offset rather than
// moved: https://github.com/xtermjs/xterm.js/blob/master/src/common/
// CircularList.ts, https://github.com/alacritty/alacritty/blob/master/
// alacritty_terminal/src/grid/storage.rs).  Unlike a terminal grid, a
// line is stored once whatever the window's width: the index of line
// starts is the only structure, as a text editor's line-start table
// (VS Code's piece tree keeps one per buffer: https://code.visualstudio.
// com/blogs/2018/03/23/text-buffer-reimplementation), so a line is found
// in O(1) and only the lines drawn are ever touched.  A line is at most
// SHW_LINE_MAX bytes (a longer one continues on the next line, cut at a
// UTF-8 boundary), so its layout and copy are bounded.
//
// Rendering (FACE_MONO at TH_PX_MONO / TH_LH_MONO x scale, on TH_WINDOW,
// padding TH_SP_MD x scale): only lines in view exist as scene commands.
// A view (one window size, @shw_view) has a fixed pool of n slots, n the
// rows that fit plus two, each a text command for the line (wrapped at
// the text column's width by the text layout, UAX #14), a gutter text
// and a status dot; line seq k always lives in slot k mod n, so while a
// line stays in view it keeps its slot and its layout, scrolling
// re-targets only the slots of lines that enter (scene_set_text) and
// moves the others (scene_set_origin), and a line that grows is laid out
// again from its changed paragraph only.  This is the recycled cell pool
// of list views (Android's RecyclerView, UIKit's reusable cells) over the
// line index.  A slot's height comes from its own layout
// (scene_text_layout + text_layout_size): wrapping is computed only for
// lines in view, and a new window size (a new view) lays out only the
// lines it shows.  Scrolling keeps an anchor, the first line drawn and
// the pixels of it above the text, rather than a total height that
// would need every line wrapped (CSS scroll anchoring's model:
// https://drafts.csswg.org/css-scroll-anchoring/); while following the
// end (the default, and again once scrolled back to it) the lines are
// placed from the end upward, the editor block below the last one, and
// a text shorter than the window starts at its top.  A frame makes only
// the edits that change something, so a new output line in a window
// that does not scroll damages that line's rows alone.  Commits: the
// view task draws on request and commits when the scene has damage; a
// commit waits while the display still holds this surface's previous
// frame unlatched (render/surface.mlir FIFO presentation), and output
// arriving meanwhile is drawn by the next pass, so a burst of output
// coalesces into at most one commit per frame.  An idle window costs
// nothing: every task sleeps on its wait object.
//
// The editor block (idle only): the prompt "r0>" in TH_INK2, the line in
// TH_INK1 (the session's line editor, apps/lineedit.mlir: grapheme-
// cluster editing and history), the caret a TH_SP_XXS x scale wide
// TH_ACCENT bar at text_layout_caret of the line's layout while the
// window has the keyboard (no blinking: Still Water), and the completion
// list below in TH_INK2, the candidates two spaces apart, the chosen one
// in TH_SELECTION.  Tab completes through sh_session_complete (in the
// runner task: an object query walks the store): one candidate replaces
// the word and adds a space, several insert their common prefix and show
// the list; Tab again cycles through it (zsh's menu completion), any
// edit or Escape hides it.  Selection: a left press anchors it at the
// text under the pointer (text_layout_hit) and a drag extends it
// (TH_SELECTION behind the glyphs, scene_set_selection);
// Ctrl+Shift+C copies it (lines joined by newlines) to the system
// clipboard (desktop/clipboard.mlir), Ctrl+Shift+V pastes (into the
// line, control bytes as spaces; to a running job's input as is).
// Keys: Return (keypad Enter alike) runs the line; while it runs the
// window shows no prompt, its title is the line (else "shell"), Ctrl-C
// interrupts and Ctrl-Z
// stops the foreground job (sh_session_interrupt / _stop), and typed
// text, Return and BackSpace go to the session's input
// (sh_session_input: a password read, sh_read_secret, echoes nothing);
// Up / Down recall history; BackSpace, Delete, arrows, Home / End,
// Ctrl+arrows (words), Ctrl-A / E / U / W / BackSpace, Ctrl-C (drop the
// line) edit; Page_Up / Page_Down (Shift or not) scroll a page, Shift +
// Up / Down a row, Shift + Home / End to the oldest line / the end, the
// wheel SHW_WHEEL_ROWS rows a detent; Ctrl-L clears the view (the lines
// stay above, reachable by scrolling back).  Typing goes back to the
// end.
//
// Tasks (per window; none of them is the hub task):
//   view task   makes the session (its history comes from the store),
//               starts the others, opens the window (desk_window_open),
//               then draws frames on request bits (@req) and commits;
//               frees everything after the window closed
//   runner      sh_session_run for each submitted line (and the
//               completion queries); after a line ends it waits until
//               the reader has taken every byte the session wrote
//               (@sh_session::@written), so the status follows the
//               output, then appends the status line
//   reader      the session's output pipe into the ring
// The hub's callbacks only edit the model under the window's lock and
// post request bits: size builds a view of the new size (a scene drawn
// from the model, a fresh surface committed once: a fresh surface has a
// free buffer, the commit does not wait) and hands it to the view task;
// key, text and pointer edit the line, the scroll and selection
// requests; close ends the session (sh_session_end: a line not yet
// started never starts, the foreground or starting one is interrupted:
// atomic with a submission under the session lock) and tells the runner to
// free the session (which cancels every job and ends the output pipe;
// the reader drains it to its end), then the view task frees the views,
// the ring and the record.
//
// API (errors negative errno):
//   shellwin_start() -> 0 | -ENODEV (no desktop) | -EBUSY (started) |
//       -ENOMEM | desk_app_register's error: registers the app and sets
//       the launcher's command-line runner (kmain, after desktop_boot)
//   shellwin_open() -> 0 | -ENODEV (not started) | -ENOMEM: a new window
//       (its task makes the session and opens it; a failure there is
//       printed "shellwin: window not opened, error -N").  Never blocks:
//       the app's launch, from the hub task
//   shellwin_open_line(line, len) -> 0 | -EINVAL (line null or len < 1) |
//       -ENODEV | -ENOMEM | desk_window_open's error: a new window that
//       runs line[0, len) at once; blocks until the window opened
//   shellwin_runner(ctx, line, len) -> shellwin_open_line(line, len): the
//       launcher's command-line runner (launcher_set_runner)
//   for tests: shellwin_stat(key) -> value (SHW_ST_*: the newest window;
//       WIN / STATE -1 without one, else -ENOENT) | -EINVAL,
//       shellwin_line(seq, buf, cap, kind_out) -> len | -ENOENT |
//       -EMSGSIZE, shellwin_prompt(buf, cap) -> len | -ENOENT | -EAGAIN
//       (no editable line) | -EMSGSIZE, shellwin_surface() -> surf | null
//   the model, for the window code and tests (w a @shwin, v a @shw_view):
//       shw_ring_init(r, bytes, lines) -> 0 | -EINVAL (not powers of two,
//       bytes below 2 SHW_LINE_MAX, lines below 2) | -ENOMEM,
//       shw_ring_fini(r), shw_ring_put(r, p, n) -> newlines taken
//       (output text), shw_ring_line(r, kind, p, n) -> seq (a whole line;
//       an open output line is closed first), shw_ring_info(r, seq,
//       len_out) -> kind | -ENOENT, shw_ring_copy(r, seq, off, buf, cap)
//       -> bytes | -ENOENT, shw_ring_first(r), shw_ring_end(r);
//       shw_win_new() -> w | null (no session), shw_win_free(w),
//       shw_win_ring(w), shw_scroll(w, rows), shw_clear(w), shw_press(w,
//       x, y), shw_drag(w, x, y), shw_release(w) (the left button),
//       shw_copy(w) -> clip_set's result | -ENODATA (no selection) |
//       -ENOMEM;
//       shw_comp_collect(pipe, scratch, list, offs, lens, out) -> total
//       (a completion's candidates: out {kept, list bytes, total, common
//       prefix bytes} over every candidate, the first SHW_COMP_MAX that
//       fit SHW_COMP_BYTES kept in list);
//       shw_view_new(w, width, height, scale) -> v | null,
//       shw_view_free(v), shw_view_scene(v), shw_view_stat(v, key, seq)
//       (SHW_VS_*), shw_draw(w, v, live) -> 0
// Costs: an output byte O(1) amortised; a frame O(n slots) plus a layout
// per line that entered or changed (O(line)) and an edit per command
// that moved; a key O(line) (the editor); a copy O(selection).
// State: @shwin per window, @shw_view per size, @shw_global once
// (guest/layout/shellwin.mlir).
module {
  llvm.mlir.global internal @shw_g() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal constant @s_app("shell\00")
  llvm.mlir.global internal constant @s_name("Shell\00")
  llvm.mlir.global internal constant @s_icon("prompt\00")
  llvm.mlir.global internal constant @s_title("shell")
  llvm.mlir.global internal constant @s_prompt("r0> ")
  llvm.mlir.global internal constant @s_exit("exit ")
  llvm.mlir.global internal constant @s_sep("  ")
  llvm.mlir.global internal constant @s_nl("\0A")
  llvm.mlir.global internal constant @s_del("\7F")
  llvm.mlir.global internal constant @s_space(" ")
  llvm.mlir.global internal constant @msg_open("shellwin: window not opened, error -\00")
  // Notices of background jobs (apps/shjob.mlir job_line): "[n] " then one
  // of these, or a line ending in " &" (a job started).
  llvm.mlir.global internal constant @n_done("Done  ")
  llvm.mlir.global internal constant @n_exit("Exit ")
  llvm.mlir.global internal constant @n_stopped("Stopped  ")
  llvm.mlir.global internal constant @n_running("Running  ")
  // Key names (io/uikeymap.mlir ui_key_lookup) in SHW_K_* order.
  llvm.mlir.global internal constant @key_names("ReturnBackSpaceDeleteLeftRightUpDownHomeEndPage_UpPage_DownTabEscapeaceluvwzKP_Enter")
  llvm.mlir.global internal constant @key_lens(dense<[6, 9, 6, 4, 5, 2, 4, 4, 3, 7, 9, 3, 6, 1, 1, 1, 1, 1, 1, 1, 1, 8]> : tensor<22xi64>) : !llvm.array<22 x i64>

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @fmt_i64(!llvm.ptr, i64, i64) -> i64
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @pipe_create(i64) -> !llvm.ptr
  llvm.func @pipe_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @pipe_get(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @pipe_close_read(!llvm.ptr)
  llvm.func @pipe_close_write(!llvm.ptr)
  llvm.func @sh_session_new(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @sh_session_free(!llvm.ptr) -> i64
  llvm.func @sh_session_run(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_session_input(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_session_interrupt(!llvm.ptr) -> i1
  llvm.func @sh_session_end(!llvm.ptr) -> i1
  llvm.func @sh_session_stop(!llvm.ptr) -> i1
  llvm.func @sh_session_editor(!llvm.ptr) -> !llvm.ptr
  llvm.func @sh_session_complete(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @sh_completion_end(!llvm.ptr)
  llvm.func @le_action(!llvm.ptr, i64) -> i64
  llvm.func @le_insert(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @le_len(!llvm.ptr) -> i64
  llvm.func @le_cursor(!llvm.ptr) -> i64
  llvm.func @le_text(!llvm.ptr) -> !llvm.ptr
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_text(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scene_set_origin(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scene_set_selection(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @scene_set_background(!llvm.ptr, i64)
  llvm.func @scene_text_layout(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @text_layout_size(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @text_layout_caret(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @text_layout_hit(!llvm.ptr, i64, i64) -> i64
  llvm.func @text_measure(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  func.func private @theme_color(i64) -> i64
  func.func private @theme_scheme() -> i64
  llvm.func @ui_key_lookup(!llvm.ptr, i64) -> i64
  llvm.func @desk_hub_state() -> !llvm.ptr
  llvm.func @launcher_set_runner(!llvm.ptr, !llvm.ptr)
  llvm.func @desk_app_register(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_window_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @desk_window_title(i64, !llvm.ptr, i64) -> i64
  llvm.func @clip_set(!llvm.ptr, i64) -> i64
  llvm.func @clip_get(!llvm.ptr, i64) -> i64
  llvm.func @clip_len() -> i64

  //===-- small helpers ------------------------------------------------------===//

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @lock(%w: !llvm.ptr) {
    %l = layout.addr %w, @shwin::@lock : !llvm.ptr
    llvm.call @mutex_lock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @unlock(%w: !llvm.ptr) {
    %l = layout.addr %w, @shwin::@lock : !llvm.ptr
    llvm.call @mutex_unlock(%l) : (!llvm.ptr) -> ()
    return
  }
  // Request bits for the view task, then its wake-up.
  func.func private @ask(%w: !llvm.ptr, %bits: i64) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %w, @shwin::@req : !llvm.ptr
    %o = llvm.atomicrmw _or %rp, %bits acq_rel : !llvm.ptr, i64
    %wake = layout.addr %w, @shwin::@wake : !llvm.ptr
    work.wake %wake, %c1
    return
  }
  // Request bits for the runner, then its wake-up.
  func.func private @jask(%w: !llvm.ptr, %bits: i64) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %w, @shwin::@jreq : !llvm.ptr
    %o = llvm.atomicrmw _or %rp, %bits acq_rel : !llvm.ptr, i64
    %wake = layout.addr %w, @shwin::@jwake : !llvm.ptr
    work.wake %wake, %c1
    return
  }
  func.func private @bump(%p: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %o = llvm.atomicrmw add %p, %c1 acq_rel : !llvm.ptr, i64
    return
  }
  // The window's key code K (@shw_global::@keys).
  func.func private @key(%k: i64) -> i64 {
    %g = llvm.mlir.addressof @shw_g : !llvm.ptr
    %st = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %c = layout.load %st, @shw_global::@keys[%k] : !llvm.ptr -> i64
    return %c : i64
  }

  //===-- the scrollback ring ------------------------------------------------===//

  func.func private @lptr(%r: !llvm.ptr, %seq: i64) -> !llvm.ptr {
    %m = layout.load %r, @shw_ring::@lmask : !llvm.ptr -> i64
    %i = arith.andi %seq, %m : i64
    %ls = layout.load %r, @shw_ring::@lines : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @shw_line
    %off = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %ls[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // The byte at stream position pos.
  func.func private @rb(%r: !llvm.ptr, %pos: i64) -> i8 {
    %m = layout.load %r, @shw_ring::@bmask : !llvm.ptr -> i64
    %i = arith.andi %pos, %m : i64
    %bs = layout.load %r, @shw_ring::@bytes : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %bs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %p : !llvm.ptr -> i8
    return %b : i8
  }

  func.func @shw_ring_init(%r: !llvm.ptr, %nb: i64, %nl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lmax = layout.constant @SHW_LINE_MAX
    %nb1 = arith.subi %nb, %c1 : i64
    %nl1 = arith.subi %nl, %c1 : i64
    %pb = arith.andi %nb, %nb1 : i64
    %pl = arith.andi %nl, %nl1 : i64
    %p2b = arith.cmpi eq, %pb, %c0 : i64
    %p2l = arith.cmpi eq, %pl, %c0 : i64
    %two = arith.muli %lmax, %c2 : i64
    %bigb = arith.cmpi sge, %nb, %two : i64
    %bigl = arith.cmpi sge, %nl, %c2 : i64
    %a = arith.andi %p2b, %p2l : i1
    %b = arith.andi %bigb, %bigl : i1
    %ok = arith.andi %a, %b : i1
    cf.cond_br %ok, ^mem, ^out(%einval : i64)
  ^mem:
    %bytes = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %lsz = layout.size @shw_line
    %lb = arith.muli %nl, %lsz : i64
    %lines = llvm.call @alloc(%lb) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %bytes, %z : !llvm.ptr
    %n1 = llvm.icmp "eq" %lines, %z : !llvm.ptr
    %oom = arith.ori %n0, %n1 : i1
    cf.cond_br %oom, ^nomem, ^init
  ^nomem:
    llvm.call @free(%bytes) : (!llvm.ptr) -> ()
    llvm.call @free(%lines) : (!llvm.ptr) -> ()
    cf.br ^out(%enomem : i64)
  ^init:
    layout.store %bytes, %r, @shw_ring::@bytes : !llvm.ptr, !llvm.ptr
    layout.store %lines, %r, @shw_ring::@lines : !llvm.ptr, !llvm.ptr
    layout.store %nb1, %r, @shw_ring::@bmask : i64, !llvm.ptr
    layout.store %nl1, %r, @shw_ring::@lmask : i64, !llvm.ptr
    layout.store %c0, %r, @shw_ring::@first : i64, !llvm.ptr
    layout.store %c0, %r, @shw_ring::@end : i64, !llvm.ptr
    layout.store %c0, %r, @shw_ring::@open : i64, !llvm.ptr
    layout.store %c0, %r, @shw_ring::@head : i64, !llvm.ptr
    layout.store %c0, %r, @shw_ring::@tail : i64, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @shw_ring_fini(%r: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %b = layout.load %r, @shw_ring::@bytes : !llvm.ptr -> !llvm.ptr
    %l = layout.load %r, @shw_ring::@lines : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%l) : (!llvm.ptr) -> ()
    layout.store %z, %r, @shw_ring::@bytes : !llvm.ptr, !llvm.ptr
    layout.store %z, %r, @shw_ring::@lines : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @shw_ring_first(%r: !llvm.ptr) -> i64 {
    %v = layout.load %r, @shw_ring::@first : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @shw_ring_end(%r: !llvm.ptr) -> i64 {
    %v = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
    return %v : i64
  }

  // Drops the oldest line (the caller knows one is kept and closed).
  func.func private @evict(%r: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %f = layout.load %r, @shw_ring::@first : !llvm.ptr -> i64
    %e = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
    %f1 = arith.addi %f, %c1 : i64
    layout.store %f1, %r, @shw_ring::@first : i64, !llvm.ptr
    %more = arith.cmpi slt, %f1, %e : i64
    %h = scf.if %more -> (i64) {
      %lp = func.call @lptr(%r, %f1) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = layout.load %lp, @shw_line::@start : !llvm.ptr -> i64
      scf.yield %s : i64
    } else {
      %t = layout.load %r, @shw_ring::@tail : !llvm.ptr -> i64
      scf.yield %t : i64
    }
    layout.store %h, %r, @shw_ring::@head : i64, !llvm.ptr
    return
  }

  // A new open line of kind at the end (the oldest dropped when the
  // index is full).
  func.func private @newline(%r: !llvm.ptr, %kind: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = layout.load %r, @shw_ring::@first : !llvm.ptr -> i64
    %e = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
    %m = layout.load %r, @shw_ring::@lmask : !llvm.ptr -> i64
    %n = arith.subi %e, %f : i64
    %full = arith.cmpi sgt, %n, %m : i64
    scf.if %full {
      func.call @evict(%r) : (!llvm.ptr) -> ()
    }
    %lp = func.call @lptr(%r, %e) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = layout.load %r, @shw_ring::@tail : !llvm.ptr -> i64
    layout.store %t, %lp, @shw_line::@start : i64, !llvm.ptr
    layout.store %c0, %lp, @shw_line::@len : i64, !llvm.ptr
    layout.store %kind, %lp, @shw_line::@kind : i64, !llvm.ptr
    %e1 = arith.addi %e, %c1 : i64
    layout.store %e1, %r, @shw_ring::@end : i64, !llvm.ptr
    layout.store %c1, %r, @shw_ring::@open : i64, !llvm.ptr
    return
  }

  // Appends byte b to the open line, dropping the oldest lines while the
  // bytes are full (the open line is at most SHW_LINE_MAX < half the
  // ring, so an older line is always there to drop).
  func.func private @putb(%r: !llvm.ptr, %b: i8) {
    %c1 = arith.constant 1 : i64
    %m = layout.load %r, @shw_ring::@bmask : !llvm.ptr -> i64
    %t = layout.load %r, @shw_ring::@tail : !llvm.ptr -> i64
    %r0 = scf.while (%d = %c1) : (i64) -> i64 {
      %h = layout.load %r, @shw_ring::@head : !llvm.ptr -> i64
      %used = arith.subi %t, %h : i64
      %full = arith.cmpi sgt, %used, %m : i64
      scf.condition(%full) %d : i64
    } do {
    ^bb0(%d: i64):
      func.call @evict(%r) : (!llvm.ptr) -> ()
      scf.yield %d : i64
    }
    %i = arith.andi %t, %m : i64
    %bs = layout.load %r, @shw_ring::@bytes : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %bs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %b, %p : i8, !llvm.ptr
    %t1 = arith.addi %t, %c1 : i64
    layout.store %t1, %r, @shw_ring::@tail : i64, !llvm.ptr
    %e = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
    %last = arith.subi %e, %c1 : i64
    %lp = func.call @lptr(%r, %last) : (!llvm.ptr, i64) -> !llvm.ptr
    %l = layout.load %lp, @shw_line::@len : !llvm.ptr -> i64
    %l1 = arith.addi %l, %c1 : i64
    layout.store %l1, %lp, @shw_line::@len : i64, !llvm.ptr
    return
  }

  // Whether the n bytes at lit match the line's bytes from stream
  // position pos (len bytes of the line left).
  func.func private @rmatch(%r: !llvm.ptr, %pos: i64, %left: i64, %lit: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fits = arith.cmpi sge, %left, %n : i64
    %r0 = scf.if %fits -> (i1) {
      %k = scf.while (%i = %c0) : (i64) -> i64 {
        %in = arith.cmpi slt, %i, %n : i64
        %same = scf.if %in -> (i1) {
          %q = arith.addi %pos, %i : i64
          %a = func.call @rb(%r, %q) : (!llvm.ptr, i64) -> i8
          %lp = llvm.getelementptr %lit[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %lp : !llvm.ptr -> i8
          %e = arith.cmpi eq, %a, %b : i8
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%same) %i : i64
      } do {
      ^bb0(%i: i64):
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1 : i64
      }
      %all = arith.cmpi eq, %k, %n : i64
      scf.yield %all : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r0 : i1
  }

  // Whether output line seq is a job notice: "[<digits>] " followed by
  // "Done  ", "Exit ", "Stopped  " or "Running  ", or ending in " &".
  func.func private @is_notice(%r: !llvm.ptr, %seq: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %lb = arith.constant 91 : i8
    %rbk = arith.constant 93 : i8
    %sp = arith.constant 32 : i8
    %amp = arith.constant 38 : i8
    %d0 = arith.constant 48 : i8
    %d9 = arith.constant 57 : i8
    %lp = func.call @lptr(%r, %seq) : (!llvm.ptr, i64) -> !llvm.ptr
    %st = layout.load %lp, @shw_line::@start : !llvm.ptr -> i64
    %len = layout.load %lp, @shw_line::@len : !llvm.ptr -> i64
    %long = arith.cmpi sge, %len, %c5 : i64
    cf.cond_br %long, ^open, ^no
  ^open:
    %b0 = func.call @rb(%r, %st) : (!llvm.ptr, i64) -> i8
    %isl = arith.cmpi eq, %b0, %lb : i8
    cf.cond_br %isl, ^digits, ^no
  ^digits:
    // Digits from byte 1, then "] ".
    %k = scf.while (%i = %c1) : (i64) -> i64 {
      %in = arith.cmpi slt, %i, %len : i64
      %dig = scf.if %in -> (i1) {
        %q = arith.addi %st, %i : i64
        %b = func.call @rb(%r, %q) : (!llvm.ptr, i64) -> i8
        %ge = arith.cmpi uge, %b, %d0 : i8
        %le = arith.cmpi ule, %b, %d9 : i8
        %d = arith.andi %ge, %le : i1
        scf.yield %d : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%dig) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %some = arith.cmpi sgt, %k, %c1 : i64
    %k2 = arith.addi %k, %c2 : i64
    %room = arith.cmpi sle, %k2, %len : i64
    %ok0 = arith.andi %some, %room : i1
    cf.cond_br %ok0, ^close, ^no
  ^close:
    %qa = arith.addi %st, %k : i64
    %ba = func.call @rb(%r, %qa) : (!llvm.ptr, i64) -> i8
    %k1 = arith.addi %k, %c1 : i64
    %qb = arith.addi %st, %k1 : i64
    %bb = func.call @rb(%r, %qb) : (!llvm.ptr, i64) -> i8
    %ea = arith.cmpi eq, %ba, %rbk : i8
    %eb = arith.cmpi eq, %bb, %sp : i8
    %eab = arith.andi %ea, %eb : i1
    cf.cond_br %eab, ^what, ^no
  ^what:
    %pos = arith.addi %st, %k2 : i64
    %left = arith.subi %len, %k2 : i64
    %sd = llvm.mlir.addressof @n_done : !llvm.ptr
    %se = llvm.mlir.addressof @n_exit : !llvm.ptr
    %ss = llvm.mlir.addressof @n_stopped : !llvm.ptr
    %sr = llvm.mlir.addressof @n_running : !llvm.ptr
    %md = func.call @rmatch(%r, %pos, %left, %sd, %c6) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %me = func.call @rmatch(%r, %pos, %left, %se, %c5) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %ms = func.call @rmatch(%r, %pos, %left, %ss, %c9) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %mr = func.call @rmatch(%r, %pos, %left, %sr, %c9) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %e2 = arith.addi %st, %len : i64
    %ql = arith.subi %e2, %c1 : i64
    %qs = arith.subi %e2, %c2 : i64
    %bl = func.call @rb(%r, %ql) : (!llvm.ptr, i64) -> i8
    %bs = func.call @rb(%r, %qs) : (!llvm.ptr, i64) -> i8
    %al = arith.cmpi eq, %bl, %amp : i8
    %as = arith.cmpi eq, %bs, %sp : i8
    %started0 = arith.andi %al, %as : i1
    %left2 = arith.cmpi sge, %left, %c2 : i64
    %started = arith.andi %started0, %left2 : i1
    %x0 = arith.ori %md, %me : i1
    %x1 = arith.ori %ms, %mr : i1
    %x2 = arith.ori %x0, %x1 : i1
    %x = arith.ori %x2, %started : i1
    return %x : i1
  ^no:
    %f = arith.constant false
    return %f : i1
  }

  // Closes the open line (an output line that is a job notice becomes
  // SHW_L_NOTICE).
  func.func private @close_line(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %o = layout.load %r, @shw_ring::@open : !llvm.ptr -> i64
    %isopen = arith.cmpi ne, %o, %c0 : i64
    scf.if %isopen {
      layout.store %c0, %r, @shw_ring::@open : i64, !llvm.ptr
      %e = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
      %last = arith.subi %e, %c1 : i64
      %lp = func.call @lptr(%r, %last) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = layout.load %lp, @shw_line::@kind : !llvm.ptr -> i64
      %ko = layout.constant @SHW_L_OUT
      %out = arith.cmpi eq, %k, %ko : i64
      scf.if %out {
        %n = func.call @is_notice(%r, %last) : (!llvm.ptr, i64) -> i1
        scf.if %n {
          %kn = layout.constant @SHW_L_NOTICE
          layout.store %kn, %lp, @shw_line::@kind : i64, !llvm.ptr
        }
      }
    }
    return
  }

  // One byte of output text into the open line (one opened when none is):
  // a line reaching SHW_LINE_MAX continues on a new line, at a UTF-8
  // sequence boundary.
  func.func private @put_text(%r: !llvm.ptr, %b: i8) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ko = layout.constant @SHW_L_OUT
    %lmax = layout.constant @SHW_LINE_MAX
    %o = layout.load %r, @shw_ring::@open : !llvm.ptr -> i64
    %closed = arith.cmpi eq, %o, %c0 : i64
    scf.if %closed {
      func.call @newline(%r, %ko) : (!llvm.ptr, i64) -> ()
    }
    %e = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
    %last = arith.subi %e, %c1 : i64
    %lp = func.call @lptr(%r, %last) : (!llvm.ptr, i64) -> !llvm.ptr
    %len = layout.load %lp, @shw_line::@len : !llvm.ptr -> i64
    %top2 = arith.constant 192 : i8
    %cont = arith.constant 128 : i8
    %hi = arith.andi %b, %top2 : i8
    %iscont = arith.cmpi eq, %hi, %cont : i8
    %lim = arith.subi %lmax, %c3 : i64
    %near = arith.cmpi sge, %len, %lim : i64
    %full = arith.cmpi sge, %len, %lmax : i64
    %t = arith.constant true
    %lead = arith.xori %iscont, %t : i1
    %split = arith.andi %near, %lead : i1
    scf.if %split {
      func.call @close_line(%r) : (!llvm.ptr) -> ()
      func.call @newline(%r, %ko) : (!llvm.ptr, i64) -> ()
    }
    // A continuation byte past the limit belongs to a malformed sequence.
    %drop = arith.andi %iscont, %full : i1
    scf.if %drop {
    } else {
      func.call @putb(%r, %b) : (!llvm.ptr, i8) -> ()
    }
    return
  }

  func.func @shw_ring_put(%r: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %tab = arith.constant 9 : i8
    %sp = arith.constant 32 : i8
    %del = arith.constant 127 : i8
    %ko = layout.constant @SHW_L_OUT
    %ts = layout.constant @SHW_TAB
    %done = scf.for %i = %c0 to %n step %c1 iter_args(%cnt = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %isnl = arith.cmpi eq, %b, %nl : i8
      %r1 = scf.if %isnl -> (i64) {
        %o = layout.load %r, @shw_ring::@open : !llvm.ptr -> i64
        %closed = arith.cmpi eq, %o, %c0 : i64
        scf.if %closed {
          func.call @newline(%r, %ko) : (!llvm.ptr, i64) -> ()
        }
        func.call @close_line(%r) : (!llvm.ptr) -> ()
        %c2 = arith.addi %cnt, %c1 : i64
        scf.yield %c2 : i64
      } else {
        %istab = arith.cmpi eq, %b, %tab : i8
        scf.if %istab {
          // Spaces to the next tab stop of the line's bytes.
          %o = layout.load %r, @shw_ring::@open : !llvm.ptr -> i64
          %closed = arith.cmpi eq, %o, %c0 : i64
          scf.if %closed {
            func.call @newline(%r, %ko) : (!llvm.ptr, i64) -> ()
          }
          %e = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
          %last = arith.subi %e, %c1 : i64
          %lp = func.call @lptr(%r, %last) : (!llvm.ptr, i64) -> !llvm.ptr
          %len = layout.load %lp, @shw_line::@len : !llvm.ptr -> i64
          %rem = arith.remui %len, %ts : i64
          %k = arith.subi %ts, %rem : i64
          scf.for %j = %c0 to %k step %c1 : i64 {
            func.call @put_text(%r, %sp) : (!llvm.ptr, i8) -> ()
          }
        } else {
          // Other control bytes (CR, escape sequences' ESC, ...) are not
          // text: the window lays out plain text, no terminal controls.
          %ctl = arith.cmpi ult, %b, %sp : i8
          %isdel = arith.cmpi eq, %b, %del : i8
          %skip = arith.ori %ctl, %isdel : i1
          scf.if %skip {
          } else {
            func.call @put_text(%r, %b) : (!llvm.ptr, i8) -> ()
          }
        }
        scf.yield %cnt : i64
      }
      scf.yield %r1 : i64
    }
    return %done : i64
  }

  func.func @shw_ring_line(%r: !llvm.ptr, %kind: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lmax = layout.constant @SHW_LINE_MAX
    func.call @close_line(%r) : (!llvm.ptr) -> ()
    func.call @newline(%r, %kind) : (!llvm.ptr, i64) -> ()
    %e = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
    %seq = arith.subi %e, %c1 : i64
    // At most SHW_LINE_MAX bytes, cut at a UTF-8 sequence boundary.
    %over = arith.cmpi sgt, %n, %lmax : i64
    %m = scf.if %over -> (i64) {
      %top2 = arith.constant 192 : i8
      %cont = arith.constant 128 : i8
      %k = scf.while (%i = %lmax) : (i64) -> i64 {
        %pos = arith.cmpi sgt, %i, %c0 : i64
        %isc = scf.if %pos -> (i1) {
          %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %q : !llvm.ptr -> i8
          %h = arith.andi %b, %top2 : i8
          %c = arith.cmpi eq, %h, %cont : i8
          scf.yield %c : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%isc) %i : i64
      } do {
      ^bb0(%i: i64):
        %i1 = arith.subi %i, %c1 : i64
        scf.yield %i1 : i64
      }
      scf.yield %k : i64
    } else {
      scf.yield %n : i64
    }
    scf.for %i = %c0 to %m step %c1 : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      func.call @putb(%r, %b) : (!llvm.ptr, i8) -> ()
    }
    layout.store %c0, %r, @shw_ring::@open : i64, !llvm.ptr
    return %seq : i64
  }

  func.func @shw_ring_info(%r: !llvm.ptr, %seq: i64, %len_out: !llvm.ptr) -> i64 {
    %enoent = arith.constant -2 : i64
    %f = layout.load %r, @shw_ring::@first : !llvm.ptr -> i64
    %e = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
    %ge = arith.cmpi sge, %seq, %f : i64
    %lt = arith.cmpi slt, %seq, %e : i64
    %in = arith.andi %ge, %lt : i1
    %k = scf.if %in -> (i64) {
      %lp = func.call @lptr(%r, %seq) : (!llvm.ptr, i64) -> !llvm.ptr
      %l = layout.load %lp, @shw_line::@len : !llvm.ptr -> i64
      llvm.store %l, %len_out : i64, !llvm.ptr
      %kd = layout.load %lp, @shw_line::@kind : !llvm.ptr -> i64
      scf.yield %kd : i64
    } else {
      scf.yield %enoent : i64
    }
    return %k : i64
  }

  func.func @shw_ring_copy(%r: !llvm.ptr, %seq: i64, %off: i64, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %one = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %k = func.call @shw_ring_info(%r, %seq, %one) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %k, %c0 : i64
    cf.cond_br %ok, ^copy, ^out(%enoent : i64)
  ^copy:
    %len = llvm.load %one : !llvm.ptr -> i64
    %o0 = arith.maxsi %off, %c0 : i64
    %o = arith.minsi %o0, %len : i64
    %left = arith.subi %len, %o : i64
    %cap0 = arith.maxsi %cap, %c0 : i64
    %n = arith.minsi %left, %cap0 : i64
    %lp = func.call @lptr(%r, %seq) : (!llvm.ptr, i64) -> !llvm.ptr
    %st = layout.load %lp, @shw_line::@start : !llvm.ptr -> i64
    %pos = arith.addi %st, %o : i64
    %m = layout.load %r, @shw_ring::@bmask : !llvm.ptr -> i64
    %i = arith.andi %pos, %m : i64
    %size = arith.addi %m, %c1 : i64
    %tillend = arith.subi %size, %i : i64
    %first = arith.minsi %n, %tillend : i64
    %rest = arith.subi %n, %first : i64
    %bs = layout.load %r, @shw_ring::@bytes : !llvm.ptr -> !llvm.ptr
    %src = llvm.getelementptr %bs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %y0 = llvm.call @memcpy(%buf, %src, %first) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %wrap = arith.cmpi sgt, %rest, %c0 : i64
    scf.if %wrap {
      %d = llvm.getelementptr %buf[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %y1 = llvm.call @memcpy(%d, %bs, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    cf.br ^out(%n : i64)
  ^out(%res: i64):
    return %res : i64
  }

  //===-- views --------------------------------------------------------------===//

  func.func private @slot(%v: !llvm.ptr, %seq: i64) -> !llvm.ptr {
    %n = layout.load %v, @shw_view::@n : !llvm.ptr -> i64
    %k = arith.remsi %seq, %n : i64
    %ss = layout.load %v, @shw_view::@slots : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @shw_slot
    %off = arith.muli %k, %sz : i64
    %p = llvm.getelementptr %ss[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Height in px of text command id (at least one line).
  func.func private @height(%v: !llvm.ptr, %id: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %sc = layout.load %v, @shw_view::@scene : !llvm.ptr -> !llvm.ptr
    %lh = layout.load %v, @shw_view::@lh : !llvm.ptr -> i64
    %l = llvm.call @scene_text_layout(%sc, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.call @text_layout_size(%l, %wp, %hp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %h = llvm.load %hp : !llvm.ptr -> i64
    %r = arith.maxsi %h, %lh : i64
    return %r : i64
  }

  // A y above the surface for commands that show nothing: an empty
  // text's bounds (an em around its origin) are damaged by its edits,
  // and there they are clamped away.
  func.func private @off_y(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %h = layout.load %v, @shw_view::@h : !llvm.ptr -> i64
    %lh = layout.load %v, @shw_view::@lh : !llvm.ptr -> i64
    %l4 = arith.muli %lh, %c4 : i64
    %t = arith.addi %h, %l4 : i64
    %y = arith.subi %c0, %t : i64
    return %y : i64
  }

  // The colour role of a line kind's text.
  func.func private @kind_role(%k: i64) -> i64 {
    %kn = layout.constant @SHW_L_NOTICE
    %ks = layout.constant @SHW_L_STATUS
    %i1 = layout.constant @TH_INK1
    %i3 = layout.constant @TH_INK3
    %cr = layout.constant @TH_CRITICAL
    %isn = arith.cmpi eq, %k, %kn : i64
    %iss = arith.cmpi eq, %k, %ks : i64
    %a = arith.select %isn, %i3, %i1 : i64
    %b = arith.select %iss, %cr, %a : i64
    return %b : i64
  }

  func.func @shw_view_new(%w: !llvm.ptr, %width: i64, %height: i64, %scale: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ok0 = arith.cmpi sgt, %width, %c0 : i64
    %ok1 = arith.cmpi sgt, %height, %c0 : i64
    %ok2 = arith.cmpi sgt, %scale, %c0 : i64
    %ok01 = arith.andi %ok0, %ok1 : i1
    %ok = arith.andi %ok01, %ok2 : i1
    cf.cond_br %ok, ^alloc, ^none
  ^none:
    return %z : !llvm.ptr
  ^alloc:
    %vsz = layout.size @shw_view
    %v = llvm.call @alloc_zeroed(%vsz) : (i64) -> !llvm.ptr
    %nov = llvm.icmp "eq" %v, %z : !llvm.ptr
    cf.cond_br %nov, ^none, ^metrics
  ^metrics:
    %mono = layout.constant @FACE_MONO
    %tpx = layout.constant @TH_PX_MONO
    %tlh = layout.constant @TH_LH_MONO
    %tpad = layout.constant @TH_SP_MD
    %tmark = layout.constant @TH_SP_SM
    %px = arith.muli %tpx, %scale : i64
    %lh = arith.muli %tlh, %scale : i64
    %pad = arith.muli %tpad, %scale : i64
    %mark = arith.muli %tmark, %scale : i64
    %meas = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %pr = llvm.mlir.addressof @s_prompt : !llvm.ptr
    %mr = llvm.call @text_measure(%mono, %px, %pr, %c4, %meas) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %gut0 = llvm.load %meas : !llvm.ptr -> i64
    %mok = arith.cmpi eq, %mr, %c0 : i64
    %gut = arith.select %mok, %gut0, %c0 : i64
    %p2 = arith.muli %pad, %c2 : i64
    %tw0 = arith.subi %width, %p2 : i64
    %tw1 = arith.subi %tw0, %gut : i64
    %tw = arith.maxsi %tw1, %px : i64
    %ah0 = arith.subi %height, %p2 : i64
    %ah = arith.maxsi %ah0, %lh : i64
    %lh1 = arith.subi %lh, %c1 : i64
    %ahr = arith.addi %ah, %lh1 : i64
    %rows = arith.divsi %ahr, %lh : i64
    %n = arith.addi %rows, %c2 : i64
    layout.store %width, %v, @shw_view::@w : i64, !llvm.ptr
    layout.store %height, %v, @shw_view::@h : i64, !llvm.ptr
    layout.store %scale, %v, @shw_view::@scale : i64, !llvm.ptr
    layout.store %n, %v, @shw_view::@n : i64, !llvm.ptr
    layout.store %px, %v, @shw_view::@px : i64, !llvm.ptr
    layout.store %lh, %v, @shw_view::@lh : i64, !llvm.ptr
    layout.store %pad, %v, @shw_view::@pad : i64, !llvm.ptr
    layout.store %gut, %v, @shw_view::@gut : i64, !llvm.ptr
    layout.store %tw, %v, @shw_view::@tw : i64, !llvm.ptr
    layout.store %mark, %v, @shw_view::@mark : i64, !llvm.ptr
    layout.store %m1, %v, @shw_view::@ed_gen : i64, !llvm.ptr
    layout.store %m1, %v, @shw_view::@comp_gen : i64, !llvm.ptr
    layout.store %m2, %v, @shw_view::@comp_sel : i64, !llvm.ptr
    layout.store %m1, %v, @shw_view::@focus : i64, !llvm.ptr
    layout.store %m1, %v, @shw_view::@top : i64, !llvm.ptr
    %sch = func.call @theme_scheme() : () -> i64
    layout.store %sch, %v, @shw_view::@scheme : i64, !llvm.ptr
    %ssz = layout.size @shw_slot
    %sb = arith.muli %n, %ssz : i64
    %slots = llvm.call @alloc_zeroed(%sb) : (i64) -> !llvm.ptr
    layout.store %slots, %v, @shw_view::@slots : !llvm.ptr, !llvm.ptr
    %c3n = arith.muli %n, %c3 : i64
    %cap = arith.addi %c3n, %c8 : i64
    %rw = layout.constant @TH_WINDOW
    %bg = func.call @theme_color(%rw) : (i64) -> i64
    %sc = llvm.call @scene_new(%width, %height, %cap, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    layout.store %sc, %v, @shw_view::@scene : !llvm.ptr, !llvm.ptr
    %nos = llvm.icmp "eq" %slots, %z : !llvm.ptr
    %nosc = llvm.icmp "eq" %sc, %z : !llvm.ptr
    %bad = arith.ori %nos, %nosc : i1
    cf.cond_br %bad, ^fail, ^cmds
  ^cmds:
    %ri1 = layout.constant @TH_INK1
    %ri2 = layout.constant @TH_INK2
    %rcr = layout.constant @TH_CRITICAL
    %racc = layout.constant @TH_ACCENT
    %ink1 = func.call @theme_color(%ri1) : (i64) -> i64
    %ink2 = func.call @theme_color(%ri2) : (i64) -> i64
    %crit = func.call @theme_color(%rcr) : (i64) -> i64
    %acc = func.call @theme_color(%racc) : (i64) -> i64
    %x0 = arith.addi %pad, %gut : i64
    %txr = layout.constant @TH_R_XS
    %rad = arith.muli %txr, %scale : i64
    %empty = layout.addr %v, @shw_view::@lbuf : !llvm.ptr
    %off = func.call @off_y(%v) : (!llvm.ptr) -> i64
    %e0 = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %sp = func.call @slot(%v, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %it = llvm.call @scene_add_text(%sc, %x0, %off, %empty, %c0, %mono, %px, %lh, %tw, %ink1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %ig = llvm.call @scene_add_text(%sc, %pad, %off, %empty, %c0, %mono, %px, %lh, %c0, %ink2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %im = llvm.call @scene_add_round_rect(%sc, %c0, %c0, %c0, %c0, %rad, %crit) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      layout.store %it, %sp, @shw_slot::@id_text : i64, !llvm.ptr
      layout.store %ig, %sp, @shw_slot::@id_gut : i64, !llvm.ptr
      layout.store %im, %sp, @shw_slot::@id_mark : i64, !llvm.ptr
      layout.store %m1, %sp, @shw_slot::@seq : i64, !llvm.ptr
      layout.store %m1, %sp, @shw_slot::@kind : i64, !llvm.ptr
      layout.store %off, %sp, @shw_slot::@y : i64, !llvm.ptr
      %e1 = arith.minsi %e, %it : i64
      %e2 = arith.minsi %ig, %im : i64
      %e3 = arith.minsi %e1, %e2 : i64
      scf.yield %e3 : i64
    }
    %iep = llvm.call @scene_add_text(%sc, %pad, %off, %empty, %c0, %mono, %px, %lh, %c0, %ink2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %ied = llvm.call @scene_add_text(%sc, %x0, %off, %empty, %c0, %mono, %px, %lh, %tw, %ink1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %icr = llvm.call @scene_add_rect(%sc, %c0, %c0, %c0, %c0, %acc) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %icp = llvm.call @scene_add_text(%sc, %x0, %off, %empty, %c0, %mono, %px, %lh, %tw, %ink2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    layout.store %iep, %v, @shw_view::@id_eprompt : i64, !llvm.ptr
    layout.store %ied, %v, @shw_view::@id_edit : i64, !llvm.ptr
    layout.store %icr, %v, @shw_view::@id_caret : i64, !llvm.ptr
    layout.store %icp, %v, @shw_view::@id_comp : i64, !llvm.ptr
    %f0 = arith.minsi %e0, %iep : i64
    %f1 = arith.minsi %ied, %icr : i64
    %f2 = arith.minsi %f0, %f1 : i64
    %f3 = arith.minsi %f2, %icp : i64
    %good = arith.cmpi sge, %f3, %c0 : i64
    cf.cond_br %good, ^done, ^fail
  ^done:
    return %v : !llvm.ptr
  ^fail:
    func.call @shw_view_free(%v) : (!llvm.ptr) -> ()
    return %z : !llvm.ptr
  }

  func.func @shw_view_free(%v: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %sf = layout.load %v, @shw_view::@surf : !llvm.ptr -> !llvm.ptr
    %hs = llvm.icmp "ne" %sf, %z : !llvm.ptr
    scf.if %hs {
      llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    }
    %sc = layout.load %v, @shw_view::@scene : !llvm.ptr -> !llvm.ptr
    %hc = llvm.icmp "ne" %sc, %z : !llvm.ptr
    scf.if %hc {
      llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    }
    %ss = layout.load %v, @shw_view::@slots : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%ss) : (!llvm.ptr) -> ()
    %eb = layout.load %v, @shw_view::@ebuf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%eb) : (!llvm.ptr) -> ()
    llvm.call @free(%v) : (!llvm.ptr) -> ()
    return
  }

  func.func @shw_view_scene(%v: !llvm.ptr) -> !llvm.ptr {
    %sc = layout.load %v, @shw_view::@scene : !llvm.ptr -> !llvm.ptr
    return %sc : !llvm.ptr
  }

  func.func @shw_view_stat(%v: !llvm.ptr, %key: i64, %arg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %ks = layout.constant @SHW_VS_SLOTS
    %kt = layout.constant @SHW_VS_TOP
    %kb = layout.constant @SHW_VS_BOTTOM
    %kl = layout.constant @SHW_VS_LAID
    %kr = layout.constant @SHW_VS_ROWS
    %n = layout.load %v, @shw_view::@n : !llvm.ptr -> i64
    %t = layout.load %v, @shw_view::@top : !llvm.ptr -> i64
    %b = layout.load %v, @shw_view::@bottom : !llvm.ptr -> i64
    %l = layout.load %v, @shw_view::@laid : !llvm.ptr -> i64
    %isr = arith.cmpi eq, %key, %kr : i64
    %rows = scf.if %isr -> (i64) {
      %ge = arith.cmpi sge, %arg, %c0 : i64
      %r = scf.if %ge -> (i64) {
        %sp = func.call @slot(%v, %arg) : (!llvm.ptr, i64) -> !llvm.ptr
        %sq = layout.load %sp, @shw_slot::@seq : !llvm.ptr -> i64
        %h = layout.load %sp, @shw_slot::@h : !llvm.ptr -> i64
        %lh = layout.load %v, @shw_view::@lh : !llvm.ptr -> i64
        %rw = arith.divsi %h, %lh : i64
        %same = arith.cmpi eq, %sq, %arg : i64
        %x = arith.select %same, %rw, %m1 : i64
        scf.yield %x : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %m1 : i64
    }
    // The text command of line arg (-1: not drawn).
    %ki = layout.constant @SHW_VS_ID
    %isi = arith.cmpi eq, %key, %ki : i64
    %ge0 = arith.cmpi sge, %arg, %c0 : i64
    %wanti = arith.andi %isi, %ge0 : i1
    %idv = scf.if %wanti -> (i64) {
      %sp = func.call @slot(%v, %arg) : (!llvm.ptr, i64) -> !llvm.ptr
      %sq = layout.load %sp, @shw_slot::@seq : !llvm.ptr -> i64
      %it = layout.load %sp, @shw_slot::@id_text : !llvm.ptr -> i64
      %same = arith.cmpi eq, %sq, %arg : i64
      %x = arith.select %same, %it, %m1 : i64
      scf.yield %x : i64
    } else {
      scf.yield %m1 : i64
    }
    %r0 = arith.cmpi eq, %key, %ks : i64
    %r1 = arith.cmpi eq, %key, %kt : i64
    %r2 = arith.cmpi eq, %key, %kb : i64
    %r3 = arith.cmpi eq, %key, %kl : i64
    %v5 = arith.select %isi, %idv, %einval : i64
    %v4 = arith.select %isr, %rows, %v5 : i64
    %v3 = arith.select %r3, %l, %v4 : i64
    %v2 = arith.select %r2, %b, %v3 : i64
    %v1 = arith.select %r1, %t, %v2 : i64
    %v0 = arith.select %r0, %n, %v1 : i64
    return %v0 : i64
  }

  // Colours of every command from the current scheme (selections are
  // applied again by the next frame).
  func.func private @restyle(%v: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %sc = layout.load %v, @shw_view::@scene : !llvm.ptr -> !llvm.ptr
    %rw = layout.constant @TH_WINDOW
    %ri2 = layout.constant @TH_INK2
    %ri1 = layout.constant @TH_INK1
    %rcr = layout.constant @TH_CRITICAL
    %racc = layout.constant @TH_ACCENT
    %bg = func.call @theme_color(%rw) : (i64) -> i64
    %ink1 = func.call @theme_color(%ri1) : (i64) -> i64
    %ink2 = func.call @theme_color(%ri2) : (i64) -> i64
    %crit = func.call @theme_color(%rcr) : (i64) -> i64
    %acc = func.call @theme_color(%racc) : (i64) -> i64
    llvm.call @scene_set_background(%sc, %bg) : (!llvm.ptr, i64) -> ()
    %n = layout.load %v, @shw_view::@n : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sp = func.call @slot(%v, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = layout.load %sp, @shw_slot::@kind : !llvm.ptr -> i64
      %role = func.call @kind_role(%k) : (i64) -> i64
      %col = func.call @theme_color(%role) : (i64) -> i64
      %it = layout.load %sp, @shw_slot::@id_text : !llvm.ptr -> i64
      %ig = layout.load %sp, @shw_slot::@id_gut : !llvm.ptr -> i64
      %im = layout.load %sp, @shw_slot::@id_mark : !llvm.ptr -> i64
      %a = llvm.call @scene_set_color(%sc, %it, %col) : (!llvm.ptr, i64, i64) -> i64
      %b = llvm.call @scene_set_color(%sc, %ig, %ink2) : (!llvm.ptr, i64, i64) -> i64
      %d = llvm.call @scene_set_color(%sc, %im, %crit) : (!llvm.ptr, i64, i64) -> i64
      layout.store %m2, %sp, @shw_slot::@sa : i64, !llvm.ptr
    }
    %iep = layout.load %v, @shw_view::@id_eprompt : !llvm.ptr -> i64
    %ied = layout.load %v, @shw_view::@id_edit : !llvm.ptr -> i64
    %icr = layout.load %v, @shw_view::@id_caret : !llvm.ptr -> i64
    %icp = layout.load %v, @shw_view::@id_comp : !llvm.ptr -> i64
    %e0 = llvm.call @scene_set_color(%sc, %iep, %ink2) : (!llvm.ptr, i64, i64) -> i64
    %e1 = llvm.call @scene_set_color(%sc, %ied, %ink1) : (!llvm.ptr, i64, i64) -> i64
    %e2 = llvm.call @scene_set_color(%sc, %icr, %acc) : (!llvm.ptr, i64, i64) -> i64
    %e3 = llvm.call @scene_set_color(%sc, %icp, %ink2) : (!llvm.ptr, i64, i64) -> i64
    layout.store %m2, %v, @shw_view::@comp_sel : i64, !llvm.ptr
    return
  }

  // Empties a slot's commands and moves them above the surface.
  func.func private @hide(%v: !llvm.ptr, %sp: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %off = func.call @off_y(%v) : (!llvm.ptr) -> i64
    %pad = layout.load %v, @shw_view::@pad : !llvm.ptr -> i64
    %gut = layout.load %v, @shw_view::@gut : !llvm.ptr -> i64
    %x0 = arith.addi %pad, %gut : i64
    %sc = layout.load %v, @shw_view::@scene : !llvm.ptr -> !llvm.ptr
    %empty = layout.addr %v, @shw_view::@lbuf : !llvm.ptr
    %it = layout.load %sp, @shw_slot::@id_text : !llvm.ptr -> i64
    %ig = layout.load %sp, @shw_slot::@id_gut : !llvm.ptr -> i64
    %im = layout.load %sp, @shw_slot::@id_mark : !llvm.ptr -> i64
    %k = layout.load %sp, @shw_slot::@kind : !llvm.ptr -> i64
    %a = llvm.call @scene_set_text(%sc, %it, %empty, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a2 = llvm.call @scene_set_origin(%sc, %it, %x0, %off) : (!llvm.ptr, i64, i64, i64) -> i64
    %kc = layout.constant @SHW_L_CMD
    %ks = layout.constant @SHW_L_STATUS
    %iscmd = arith.cmpi eq, %k, %kc : i64
    scf.if %iscmd {
      %b = llvm.call @scene_set_text(%sc, %ig, %empty, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %b2 = llvm.call @scene_set_origin(%sc, %ig, %pad, %off) : (!llvm.ptr, i64, i64, i64) -> i64
    }
    %isst = arith.cmpi eq, %k, %ks : i64
    scf.if %isst {
      %d = llvm.call @scene_set_rect(%sc, %im, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    }
    layout.store %m1, %sp, @shw_slot::@seq : i64, !llvm.ptr
    layout.store %m1, %sp, @shw_slot::@kind : i64, !llvm.ptr
    layout.store %c0, %sp, @shw_slot::@len : i64, !llvm.ptr
    layout.store %off, %sp, @shw_slot::@y : i64, !llvm.ptr
    return
  }

  // Line seq in its slot (laid out again only when the slot shows
  // something else or the line grew): its height in px, -1 when the
  // ring no longer has it.
  func.func private @fetch(%w: !llvm.ptr, %v: !llvm.ptr, %seq: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %min = arith.constant -9223372036854775807 : i64
    %sp = func.call @slot(%v, %seq) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = layout.addr %w, @shwin::@ring : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %buf = layout.addr %v, @shw_view::@lbuf : !llvm.ptr
    %lmax = layout.constant @SHW_LINE_MAX
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %kind = func.call @shw_ring_info(%r, %seq, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %gone = arith.cmpi slt, %kind, %c0 : i64
    cf.cond_br %gone, ^gone, ^have
  ^gone:
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    return %m1 : i64
  ^have:
    %len = llvm.load %lenp : !llvm.ptr -> i64
    %sseq = layout.load %sp, @shw_slot::@seq : !llvm.ptr -> i64
    %slen = layout.load %sp, @shw_slot::@len : !llvm.ptr -> i64
    %skind = layout.load %sp, @shw_slot::@kind : !llvm.ptr -> i64
    %e0 = arith.cmpi eq, %sseq, %seq : i64
    %e1 = arith.cmpi eq, %slen, %len : i64
    %e2 = arith.cmpi eq, %skind, %kind : i64
    %e01 = arith.andi %e0, %e1 : i1
    %same = arith.andi %e01, %e2 : i1
    cf.cond_br %same, ^same, ^set
  ^same:
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %hs = layout.load %sp, @shw_slot::@h : !llvm.ptr -> i64
    return %hs : i64
  ^set:
    %n = func.call @shw_ring_copy(%r, %seq, %c0, %buf, %lmax) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %sc = layout.load %v, @shw_view::@scene : !llvm.ptr -> !llvm.ptr
    %it = layout.load %sp, @shw_slot::@id_text : !llvm.ptr -> i64
    %ig = layout.load %sp, @shw_slot::@id_gut : !llvm.ptr -> i64
    %im = layout.load %sp, @shw_slot::@id_mark : !llvm.ptr -> i64
    %st = llvm.call @scene_set_text(%sc, %it, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %kc = layout.constant @SHW_L_CMD
    %ks = layout.constant @SHW_L_STATUS
    %newkind = arith.cmpi ne, %skind, %kind : i64
    scf.if %newkind {
      %role = func.call @kind_role(%kind) : (i64) -> i64
      %col = func.call @theme_color(%role) : (i64) -> i64
      %a = llvm.call @scene_set_color(%sc, %it, %col) : (!llvm.ptr, i64, i64) -> i64
      // The gutter: the prompt beside a command line.
      %wascmd = arith.cmpi eq, %skind, %kc : i64
      %iscmd = arith.cmpi eq, %kind, %kc : i64
      scf.if %iscmd {
        %pr = llvm.mlir.addressof @s_prompt : !llvm.ptr
        %c3 = arith.constant 3 : i64
        %g = llvm.call @scene_set_text(%sc, %ig, %pr, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      } else {
        scf.if %wascmd {
          %g = llvm.call @scene_set_text(%sc, %ig, %buf, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %off = func.call @off_y(%v) : (!llvm.ptr) -> i64
          %pad = layout.load %v, @shw_view::@pad : !llvm.ptr -> i64
          %g2 = llvm.call @scene_set_origin(%sc, %ig, %pad, %off) : (!llvm.ptr, i64, i64, i64) -> i64
        }
      }
      %wasst = arith.cmpi eq, %skind, %ks : i64
      scf.if %wasst {
        %d = llvm.call @scene_set_rect(%sc, %im, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      }
    }
    layout.store %seq, %sp, @shw_slot::@seq : i64, !llvm.ptr
    layout.store %len, %sp, @shw_slot::@len : i64, !llvm.ptr
    layout.store %kind, %sp, @shw_slot::@kind : i64, !llvm.ptr
    layout.store %m2, %sp, @shw_slot::@sa : i64, !llvm.ptr
    layout.store %min, %sp, @shw_slot::@y : i64, !llvm.ptr
    %h = func.call @height(%v, %it) : (!llvm.ptr, i64) -> i64
    layout.store %h, %sp, @shw_slot::@h : i64, !llvm.ptr
    %ld = layout.load %v, @shw_view::@laid : !llvm.ptr -> i64
    %ld1 = arith.addi %ld, %c1 : i64
    layout.store %ld1, %v, @shw_view::@laid : i64, !llvm.ptr
    return %h : i64
  }

  // Moves a shown slot's commands to top y.
  func.func private @place(%v: !llvm.ptr, %sp: !llvm.ptr, %y: i64) {
    %c2 = arith.constant 2 : i64
    %old = layout.load %sp, @shw_slot::@y : !llvm.ptr -> i64
    %moved = arith.cmpi ne, %old, %y : i64
    scf.if %moved {
      %sc = layout.load %v, @shw_view::@scene : !llvm.ptr -> !llvm.ptr
      %pad = layout.load %v, @shw_view::@pad : !llvm.ptr -> i64
      %gut = layout.load %v, @shw_view::@gut : !llvm.ptr -> i64
      %lh = layout.load %v, @shw_view::@lh : !llvm.ptr -> i64
      %mk = layout.load %v, @shw_view::@mark : !llvm.ptr -> i64
      %x0 = arith.addi %pad, %gut : i64
      %it = layout.load %sp, @shw_slot::@id_text : !llvm.ptr -> i64
      %a = llvm.call @scene_set_origin(%sc, %it, %x0, %y) : (!llvm.ptr, i64, i64, i64) -> i64
      %k = layout.load %sp, @shw_slot::@kind : !llvm.ptr -> i64
      %kc = layout.constant @SHW_L_CMD
      %ks = layout.constant @SHW_L_STATUS
      %iscmd = arith.cmpi eq, %k, %kc : i64
      scf.if %iscmd {
        %ig = layout.load %sp, @shw_slot::@id_gut : !llvm.ptr -> i64
        %b = llvm.call @scene_set_origin(%sc, %ig, %pad, %y) : (!llvm.ptr, i64, i64, i64) -> i64
      }
      %isst = arith.cmpi eq, %k, %ks : i64
      scf.if %isst {
        // A dot centred on the first row, at the gutter's start.
        %im = layout.load %sp, @shw_slot::@id_mark : !llvm.ptr -> i64
        %dy0 = arith.subi %lh, %mk : i64
        %dy = arith.divsi %dy0, %c2 : i64
        %my = arith.addi %y, %dy : i64
        %d = llvm.call @scene_set_rect(%sc, %im, %pad, %my, %mk, %mk) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      }
      layout.store %y, %sp, @shw_slot::@y : i64, !llvm.ptr
    }
    return
  }

  // The drawn line and byte under window point (x, y): rows above the
  // first drawn line take its first row, below the last its last row.
  // seq -1: nothing drawn.
  func.func private @hit(%v: !llvm.ptr, %x: i64, %y: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %top = layout.load %v, @shw_view::@top : !llvm.ptr -> i64
    %bot = layout.load %v, @shw_view::@bottom : !llvm.ptr -> i64
    %any = arith.cmpi slt, %top, %bot : i64
    %tz = arith.cmpi sge, %top, %c0 : i64
    %ok = arith.andi %any, %tz : i1
    cf.cond_br %ok, ^find, ^none
  ^none:
    return %m1, %c0 : i64, i64
  ^find:
    %last = arith.subi %bot, %c1 : i64
    %seq = scf.while (%s = %top) : (i64) -> i64 {
      %more = arith.cmpi slt, %s, %last : i64
      %go = scf.if %more -> (i1) {
        %sp = func.call @slot(%v, %s) : (!llvm.ptr, i64) -> !llvm.ptr
        %sy = layout.load %sp, @shw_slot::@y : !llvm.ptr -> i64
        %sh = layout.load %sp, @shw_slot::@h : !llvm.ptr -> i64
        %end = arith.addi %sy, %sh : i64
        %below = arith.cmpi sge, %y, %end : i64
        scf.yield %below : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %s : i64
    } do {
    ^bb0(%s: i64):
      %s1 = arith.addi %s, %c1 : i64
      scf.yield %s1 : i64
    }
    %sp = func.call @slot(%v, %seq) : (!llvm.ptr, i64) -> !llvm.ptr
    %sy = layout.load %sp, @shw_slot::@y : !llvm.ptr -> i64
    %it = layout.load %sp, @shw_slot::@id_text : !llvm.ptr -> i64
    %sc = layout.load %v, @shw_view::@scene : !llvm.ptr -> !llvm.ptr
    %l = llvm.call @scene_text_layout(%sc, %it) : (!llvm.ptr, i64) -> !llvm.ptr
    %pad = layout.load %v, @shw_view::@pad : !llvm.ptr -> i64
    %gut = layout.load %v, @shw_view::@gut : !llvm.ptr -> i64
    %x0 = arith.addi %pad, %gut : i64
    %lx = arith.subi %x, %x0 : i64
    %ly = arith.subi %y, %sy : i64
    %off = llvm.call @text_layout_hit(%l, %lx, %ly) : (!llvm.ptr, i64, i64) -> i64
    return %seq, %off : i64, i64
  }

  // (a, b) <= (c, d) in (line, byte) order.
  func.func private @pos_le(%a: i64, %b: i64, %c: i64, %d: i64) -> i1 {
    %lt = arith.cmpi slt, %a, %c : i64
    %eq = arith.cmpi eq, %a, %c : i64
    %le = arith.cmpi sle, %b, %d : i64
    %e = arith.andi %eq, %le : i1
    %r = arith.ori %lt, %e : i1
    return %r : i1
  }

  //===-- a frame ------------------------------------------------------------===//

  // Lines from top (toff px of it above the text area) down to the
  // bottom of the text area: their slots' @ny.  -> (one past the last
  // line placed, the y below it).
  func.func private @place_down(%w: !llvm.ptr, %v: !llvm.ptr, %top: i64, %toff: i64, %end: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pad = layout.load %v, @shw_view::@pad : !llvm.ptr -> i64
    %hh = layout.load %v, @shw_view::@h : !llvm.ptr -> i64
    %blim = arith.subi %hh, %pad : i64
    %y0 = arith.subi %pad, %toff : i64
    %r:2 = scf.while (%s = %top, %y = %y0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %s, %end : i64
      %room = arith.cmpi slt, %y, %blim : i64
      %go0 = arith.andi %more, %room : i1
      %go = scf.if %go0 -> (i1) {
        %h = func.call @fetch(%w, %v, %s) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %have = arith.cmpi sge, %h, %c0 : i64
        scf.yield %have : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %s, %y : i64, i64
    } do {
    ^bb0(%s: i64, %y: i64):
      %sp = func.call @slot(%v, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %y, %sp, @shw_slot::@ny : i64, !llvm.ptr
      %h = layout.load %sp, @shw_slot::@h : !llvm.ptr -> i64
      %y1 = arith.addi %y, %h : i64
      %s1 = arith.addi %s, %c1 : i64
      scf.yield %s1, %y1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Lines from end - 1 up, the last one's bottom at ybot, while the text
  // area has room (not above lo); a shorter text starts at the top.
  // -> (first line placed, px of it above the text area, the y below
  // the last line).
  func.func private @place_up(%w: !llvm.ptr, %v: !llvm.ptr, %lo: i64, %end: i64, %ybot: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pad = layout.load %v, @shw_view::@pad : !llvm.ptr -> i64
    %e1 = arith.subi %end, %c1 : i64
    %r:2 = scf.while (%s = %e1, %y = %ybot) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi sge, %s, %lo : i64
      %room = arith.cmpi sgt, %y, %pad : i64
      %go0 = arith.andi %more, %room : i1
      %r2:2 = scf.if %go0 -> (i1, i64) {
        %h = func.call @fetch(%w, %v, %s) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %have = arith.cmpi sge, %h, %c0 : i64
        %ny = arith.subi %y, %h : i64
        scf.if %have {
          %sp = func.call @slot(%v, %s) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %ny, %sp, @shw_slot::@ny : i64, !llvm.ptr
        }
        %yn = arith.select %have, %ny, %y : i64
        scf.yield %have, %yn : i1, i64
      } else {
        %f = arith.constant false
        scf.yield %f, %y : i1, i64
      }
      scf.condition(%r2#0) %s, %r2#1 : i64, i64
    } do {
    ^bb0(%s: i64, %y: i64):
      %s1 = arith.subi %s, %c1 : i64
      scf.yield %s1, %y : i64, i64
    }
    %top = arith.addi %r#0, %c1 : i64
    %short = arith.cmpi sgt, %r#1, %pad : i64
    %shift = scf.if %short -> (i64) {
      %d = arith.subi %r#1, %pad : i64
      scf.for %s = %top to %end step %c1 : i64 {
        %sp = func.call @slot(%v, %s) : (!llvm.ptr, i64) -> !llvm.ptr
        %ny = layout.load %sp, @shw_slot::@ny : !llvm.ptr -> i64
        %ny1 = arith.subi %ny, %d : i64
        layout.store %ny1, %sp, @shw_slot::@ny : i64, !llvm.ptr
      }
      scf.yield %d : i64
    } else {
      scf.yield %c0 : i64
    }
    %ytop = arith.subi %r#1, %shift : i64
    %toff = arith.subi %pad, %ytop : i64
    %yb = arith.subi %ybot, %shift : i64
    return %top, %toff, %yb : i64, i64, i64
  }

  // Moves the anchor (t, o: px of line t above the text area) by delta
  // rows within lines [first, end).
  func.func private @scroll_by(%w: !llvm.ptr, %v: !llvm.ptr, %t0: i64, %o0: i64, %delta: i64, %first: i64, %end: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lh = layout.load %v, @shw_view::@lh : !llvm.ptr -> i64
    %e1 = arith.subi %end, %c1 : i64
    %ta = arith.maxsi %t0, %first : i64
    %t = arith.minsi %ta, %e1 : i64
    %dpx = arith.muli %delta, %lh : i64
    %o = arith.addi %o0, %dpx : i64
    // Up: earlier lines while the offset is negative.
    %u:2 = scf.while (%s = %t, %off = %o) : (i64, i64) -> (i64, i64) {
      %neg = arith.cmpi slt, %off, %c0 : i64
      %above = arith.cmpi sgt, %s, %first : i64
      %go = arith.andi %neg, %above : i1
      scf.condition(%go) %s, %off : i64, i64
    } do {
    ^bb0(%s: i64, %off: i64):
      %s1 = arith.subi %s, %c1 : i64
      %h = func.call @fetch(%w, %v, %s1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %h0 = arith.maxsi %h, %c0 : i64
      %off1 = arith.addi %off, %h0 : i64
      scf.yield %s1, %off1 : i64, i64
    }
    %uo = arith.maxsi %u#1, %c0 : i64
    // Down: later lines while the offset passes the line.
    %d:2 = scf.while (%s = %u#0, %off = %uo) : (i64, i64) -> (i64, i64) {
      %below = arith.cmpi slt, %s, %e1 : i64
      %go = scf.if %below -> (i1) {
        %h = func.call @fetch(%w, %v, %s) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %past = arith.cmpi sge, %off, %h : i64
        %have = arith.cmpi sge, %h, %c0 : i64
        %g = arith.andi %past, %have : i1
        scf.yield %g : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %s, %off : i64, i64
    } do {
    ^bb0(%s: i64, %off: i64):
      %sp = func.call @slot(%v, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %h = layout.load %sp, @shw_slot::@h : !llvm.ptr -> i64
      %off1 = arith.subi %off, %h : i64
      %s1 = arith.addi %s, %c1 : i64
      scf.yield %s1, %off1 : i64, i64
    }
    // The last line keeps its last row in sight.
    %h = func.call @fetch(%w, %v, %d#0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %hl = arith.subi %h, %lh : i64
    %hl0 = arith.maxsi %hl, %c0 : i64
    %islast = arith.cmpi eq, %d#0, %e1 : i64
    %cl = arith.minsi %d#1, %hl0 : i64
    %fo = arith.select %islast, %cl, %d#1 : i64
    return %d#0, %fo : i64, i64
  }

  // One frame of view v of window w: the editor block, the scroll, the
  // lines in their slots, the selection; returns 0.  live: the view task
  // takes the pending scroll rows and pointer points (a view made by
  // size only shows the state).
  func.func @shw_draw(%w: !llvm.ptr, %v: !llvm.ptr, %live: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = arith.constant true
    %sc = layout.load %v, @shw_view::@scene : !llvm.ptr -> !llvm.ptr
    %n = layout.load %v, @shw_view::@n : !llvm.ptr -> i64
    %lh = layout.load %v, @shw_view::@lh : !llvm.ptr -> i64
    %pad = layout.load %v, @shw_view::@pad : !llvm.ptr -> i64
    %gut = layout.load %v, @shw_view::@gut : !llvm.ptr -> i64
    %hh = layout.load %v, @shw_view::@h : !llvm.ptr -> i64
    %scale = layout.load %v, @shw_view::@scale : !llvm.ptr -> i64
    %x0 = arith.addi %pad, %gut : i64
    %blim = arith.subi %hh, %pad : i64
    %empty = layout.addr %v, @shw_view::@lbuf : !llvm.ptr
    %rsel = layout.constant @TH_SELECTION
    %selc = func.call @theme_color(%rsel) : (i64) -> i64
    %sch = func.call @theme_scheme() : () -> i64
    %vsch = layout.load %v, @shw_view::@scheme : !llvm.ptr -> i64
    %newsch = arith.cmpi ne, %sch, %vsch : i64
    scf.if %newsch {
      func.call @restyle(%v) : (!llvm.ptr) -> ()
      layout.store %sch, %v, @shw_view::@scheme : i64, !llvm.ptr
    }
    %live1 = arith.cmpi ne, %live, %c0 : i64
    %r = layout.addr %w, @shwin::@ring : !llvm.ptr

    //--- the state, under the lock
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %state = layout.load %w, @shwin::@state : !llvm.ptr -> i64
    %focus = layout.load %w, @shwin::@focus : !llvm.ptr -> i64
    %first = layout.load %r, @shw_ring::@first : !llvm.ptr -> i64
    %end = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
    %mark = layout.load %w, @shwin::@mark : !llvm.ptr -> i64
    %follow0 = layout.load %w, @shwin::@follow : !llvm.ptr -> i64
    %wtop = layout.load %w, @shwin::@top : !llvm.ptr -> i64
    %wtoff = layout.load %w, @shwin::@top_off : !llvm.ptr -> i64
    %sgen = layout.load %w, @shwin::@sgen : !llvm.ptr -> i64
    %sd = layout.load %w, @shwin::@sdelta : !llvm.ptr -> i64
    %delta = arith.select %live1, %sd, %c0 : i64
    scf.if %live1 {
      layout.store %c0, %w, @shwin::@sdelta : i64, !llvm.ptr
    }
    %s = layout.load %w, @shwin::@session : !llvm.ptr -> !llvm.ptr
    %hasS = llvm.icmp "ne" %s, %z : !llvm.ptr
    %le = scf.if %hasS -> (!llvm.ptr) {
      %e = llvm.call @sh_session_editor(%s) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %e : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    %hasle = llvm.icmp "ne" %le, %z : !llvm.ptr
    %sidle = layout.constant @SHW_S_IDLE
    %isidle = arith.cmpi eq, %state, %sidle : i64
    %idle = arith.andi %isidle, %hasle : i1
    %edgen = layout.load %w, @shwin::@ed_gen : !llvm.ptr -> i64
    %vedgen = layout.load %v, @shw_view::@ed_gen : !llvm.ptr -> i64
    %edchg = arith.cmpi ne, %edgen, %vedgen : i64
    %ednew = arith.andi %idle, %edchg : i1
    %elen = scf.if %ednew -> (i64) {
      %l = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
      %cur = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
      layout.store %cur, %v, @shw_view::@ed_cur : i64, !llvm.ptr
      %cap = layout.load %v, @shw_view::@ecap : !llvm.ptr -> i64
      %small = arith.cmpi slt, %cap, %l : i64
      scf.if %small {
        %old = layout.load %v, @shw_view::@ebuf : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%old) : (!llvm.ptr) -> ()
        %c2l = arith.muli %l, %c2 : i64
        %nc = arith.maxsi %c2l, %c64 : i64
        %nb = llvm.call @alloc(%nc) : (i64) -> !llvm.ptr
        %got = llvm.icmp "ne" %nb, %z : !llvm.ptr
        %ncap = arith.select %got, %nc, %c0 : i64
        layout.store %nb, %v, @shw_view::@ebuf : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %v, @shw_view::@ecap : i64, !llvm.ptr
      }
      %cap2 = layout.load %v, @shw_view::@ecap : !llvm.ptr -> i64
      %eb = layout.load %v, @shw_view::@ebuf : !llvm.ptr -> !llvm.ptr
      %take = arith.minsi %l, %cap2 : i64
      %txt = llvm.call @le_text(%le) : (!llvm.ptr) -> !llvm.ptr
      %y = llvm.call @memcpy(%eb, %txt, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %take : i64
    } else {
      scf.yield %c0 : i64
    }
    // The completion list: shown while the line is as completed.
    %cn = layout.load %w, @shwin::@comp_n : !llvm.ptr -> i64
    %cg = layout.load %w, @shwin::@comp_gen : !llvm.ptr -> i64
    %csel = layout.load %w, @shwin::@comp_sel : !llvm.ptr -> i64
    %hascn = arith.cmpi sgt, %cn, %c1 : i64
    %cgok = arith.cmpi eq, %cg, %edgen : i64
    %cs0 = arith.andi %idle, %hascn : i1
    %cshow = arith.andi %cs0, %cgok : i1
    %vcg = layout.load %v, @shw_view::@comp_gen : !llvm.ptr -> i64
    %cchg = arith.cmpi ne, %vcg, %cg : i64
    %cnew = arith.andi %cshow, %cchg : i1
    %clen = scf.if %cnew -> (i64) {
      %l = layout.load %w, @shwin::@comp_len : !llvm.ptr -> i64
      %src = layout.addr %w, @shwin::@comp_buf : !llvm.ptr
      %dst = layout.addr %v, @shw_view::@cbuf : !llvm.ptr
      %y = llvm.call @memcpy(%dst, %src, %l) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %l : i64
    } else {
      scf.yield %c0 : i64
    }
    %hsel = arith.cmpi sge, %csel, %c0 : i64
    %csi = arith.select %hsel, %csel, %c0 : i64
    %coff0 = layout.load %w, @shwin::@comp_off[%csi] : !llvm.ptr -> i64
    %clen0 = layout.load %w, @shwin::@comp_clen[%csi] : !llvm.ptr -> i64
    %cso = arith.select %hsel, %coff0, %c0 : i64
    %cse0 = arith.addi %coff0, %clen0 : i64
    %cse = arith.select %hsel, %cse0, %c0 : i64
    // Selection and the pointer points for it.
    %sel0 = layout.load %w, @shwin::@sel : !llvm.ptr -> i64
    %sas0 = layout.load %w, @shwin::@sa_seq : !llvm.ptr -> i64
    %sao0 = layout.load %w, @shwin::@sa_off : !llvm.ptr -> i64
    %sbs0 = layout.load %w, @shwin::@sb_seq : !llvm.ptr -> i64
    %sbo0 = layout.load %w, @shwin::@sb_off : !llvm.ptr -> i64
    %ppon0 = layout.load %w, @shwin::@pp_on : !llvm.ptr -> i64
    %ppx = layout.load %w, @shwin::@pp_x : !llvm.ptr -> i64
    %ppy = layout.load %w, @shwin::@pp_y : !llvm.ptr -> i64
    %pdon0 = layout.load %w, @shwin::@pd_on : !llvm.ptr -> i64
    %pdx = layout.load %w, @shwin::@pd_x : !llvm.ptr -> i64
    %pdy = layout.load %w, @shwin::@pd_y : !llvm.ptr -> i64
    %ppon = arith.select %live1, %ppon0, %c0 : i64
    %pdon = arith.select %live1, %pdon0, %c0 : i64
    scf.if %live1 {
      layout.store %c0, %w, @shwin::@pp_on : i64, !llvm.ptr
      layout.store %c0, %w, @shwin::@pd_on : i64, !llvm.ptr
    }
    func.call @unlock(%w) : (!llvm.ptr) -> ()

    //--- the editor block (prompt, line, caret, completion list)
    %pr = llvm.mlir.addressof @s_prompt : !llvm.ptr
    %iep = layout.load %v, @shw_view::@id_eprompt : !llvm.ptr -> i64
    %ied = layout.load %v, @shw_view::@id_edit : !llvm.ptr -> i64
    %icr = layout.load %v, @shw_view::@id_caret : !llvm.ptr -> i64
    %icp = layout.load %v, @shw_view::@id_comp : !llvm.ptr -> i64
    %edon = layout.load %v, @shw_view::@ed_on : !llvm.ptr -> i64
    %wason = arith.cmpi ne, %edon, %c0 : i64
    %vcn = layout.load %v, @shw_view::@comp_n : !llvm.ptr -> i64
    %compon = arith.cmpi ne, %vcn, %c0 : i64
    %heights:2 = scf.if %idle -> (i64, i64) {
      %wasoff = arith.xori %wason, %t : i1
      scf.if %wasoff {
        %a = llvm.call @scene_set_text(%sc, %iep, %pr, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        layout.store %c1, %v, @shw_view::@ed_on : i64, !llvm.ptr
      }
      scf.if %ednew {
        %eb = layout.load %v, @shw_view::@ebuf : !llvm.ptr -> !llvm.ptr
        %a = llvm.call @scene_set_text(%sc, %ied, %eb, %elen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        layout.store %edgen, %v, @shw_view::@ed_gen : i64, !llvm.ptr
      }
      %eh = func.call @height(%v, %ied) : (!llvm.ptr, i64) -> i64
      %ch = scf.if %cshow -> (i64) {
        scf.if %cnew {
          %cb = layout.addr %v, @shw_view::@cbuf : !llvm.ptr
          %a = llvm.call @scene_set_text(%sc, %icp, %cb, %clen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          layout.store %cg, %v, @shw_view::@comp_gen : i64, !llvm.ptr
          layout.store %m2, %v, @shw_view::@comp_sel : i64, !llvm.ptr
          layout.store %c1, %v, @shw_view::@comp_n : i64, !llvm.ptr
        }
        %vsel = layout.load %v, @shw_view::@comp_sel : !llvm.ptr -> i64
        %selchg = arith.cmpi ne, %vsel, %csel : i64
        scf.if %selchg {
          %a = llvm.call @scene_set_selection(%sc, %icp, %cso, %cse, %selc) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          layout.store %csel, %v, @shw_view::@comp_sel : i64, !llvm.ptr
        }
        %h = func.call @height(%v, %icp) : (!llvm.ptr, i64) -> i64
        scf.yield %h : i64
      } else {
        scf.if %compon {
          %off = func.call @off_y(%v) : (!llvm.ptr) -> i64
          %a = llvm.call @scene_set_text(%sc, %icp, %empty, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %a2 = llvm.call @scene_set_origin(%sc, %icp, %x0, %off) : (!llvm.ptr, i64, i64, i64) -> i64
          layout.store %c0, %v, @shw_view::@comp_n : i64, !llvm.ptr
          layout.store %m1, %v, @shw_view::@comp_gen : i64, !llvm.ptr
        }
        scf.yield %c0 : i64
      }
      scf.yield %eh, %ch : i64, i64
    } else {
      scf.if %wason {
        %off = func.call @off_y(%v) : (!llvm.ptr) -> i64
        %a = llvm.call @scene_set_text(%sc, %iep, %empty, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %b = llvm.call @scene_set_text(%sc, %ied, %empty, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %a2 = llvm.call @scene_set_origin(%sc, %iep, %pad, %off) : (!llvm.ptr, i64, i64, i64) -> i64
        %b2 = llvm.call @scene_set_origin(%sc, %ied, %x0, %off) : (!llvm.ptr, i64, i64, i64) -> i64
        %d = llvm.call @scene_set_rect(%sc, %icr, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
        layout.store %c0, %v, @shw_view::@ed_on : i64, !llvm.ptr
        layout.store %m1, %v, @shw_view::@ed_gen : i64, !llvm.ptr
      }
      scf.if %compon {
        %off = func.call @off_y(%v) : (!llvm.ptr) -> i64
        %a = llvm.call @scene_set_text(%sc, %icp, %empty, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %a2 = llvm.call @scene_set_origin(%sc, %icp, %x0, %off) : (!llvm.ptr, i64, i64, i64) -> i64
        layout.store %c0, %v, @shw_view::@comp_n : i64, !llvm.ptr
        layout.store %m1, %v, @shw_view::@comp_gen : i64, !llvm.ptr
      }
      scf.yield %c0, %c0 : i64, i64
    }
    %eblock = arith.addi %heights#0, %heights#1 : i64

    //--- scroll: the rows asked for move the anchor (leaving follow)
    %lo = arith.maxsi %first, %mark : i64
    %has = arith.cmpi slt, %first, %end : i64
    %dnz = arith.cmpi ne, %delta, %c0 : i64
    %fol0 = arith.cmpi ne, %follow0, %c0 : i64
    // An anchor (not following) always passes through scroll_by, delta 0
    // included: its offset was measured in the view that set it, and a
    // new size can make it exceed the line's height here.
    %nfol0 = arith.xori %fol0, %t : i1
    %move = arith.ori %dnz, %nfol0 : i1
    %scroll = arith.andi %move, %has : i1
    %vtop = layout.load %v, @shw_view::@top : !llvm.ptr -> i64
    %vtoff = layout.load %v, @shw_view::@top_off : !llvm.ptr -> i64
    %vdrawn = arith.cmpi sge, %vtop, %c0 : i64
    %ft = arith.select %vdrawn, %vtop, %lo : i64
    %fo = arith.select %vdrawn, %vtoff, %c0 : i64
    %at = arith.select %fol0, %ft, %wtop : i64
    %ao = arith.select %fol0, %fo, %wtoff : i64
    %anc:3 = scf.if %scroll -> (i1, i64, i64) {
      %q:2 = func.call @scroll_by(%w, %v, %at, %ao, %delta, %first, %end) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64)
      %f = arith.constant false
      scf.yield %f, %q#0, %q#1 : i1, i64, i64
    } else {
      scf.yield %fol0, %wtop, %wtoff : i1, i64, i64
    }

    //--- placement: from the anchor down, else from the end up
    %nofol = arith.xori %anc#0, %t : i1
    %anchored = arith.andi %nofol, %has : i1
    %down:3 = scf.if %anchored -> (i64, i64, i1) {
      %below = arith.cmpi slt, %anc#1, %first : i64
      %tt = arith.maxsi %anc#1, %first : i64
      %e1 = arith.subi %end, %c1 : i64
      %tt1 = arith.minsi %tt, %e1 : i64
      %oo = arith.select %below, %c0, %anc#2 : i64
      %pdn:2 = func.call @place_down(%w, %v, %tt1, %oo, %end) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> (i64, i64)
      // The end in sight with room to spare: follow it again.
      %atend = arith.cmpi eq, %pdn#0, %end : i64
      %yb = arith.addi %pdn#1, %eblock : i64
      %room = arith.cmpi sle, %yb, %blim : i64
      %back = arith.andi %atend, %room : i1
      layout.store %tt1, %v, @shw_view::@top : i64, !llvm.ptr
      layout.store %oo, %v, @shw_view::@top_off : i64, !llvm.ptr
      %edy0 = arith.select %atend, %pdn#1, %hh : i64
      scf.yield %pdn#0, %edy0, %back : i64, i64, i1
    } else {
      scf.yield %end, %c0, %t : i64, i64, i1
    }
    %fol = arith.ori %anc#0, %down#2 : i1
    %placed:2 = scf.if %fol -> (i64, i64) {
      %ybot = arith.subi %blim, %eblock : i64
      %pu:3 = func.call @place_up(%w, %v, %lo, %end, %ybot) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
      layout.store %pu#0, %v, @shw_view::@top : i64, !llvm.ptr
      layout.store %pu#1, %v, @shw_view::@top_off : i64, !llvm.ptr
      scf.yield %end, %pu#2 : i64, i64
    } else {
      scf.yield %down#0, %down#1 : i64, i64
    }
    %bottom = arith.select %fol, %end, %placed#0 : i64
    layout.store %bottom, %v, @shw_view::@bottom : i64, !llvm.ptr
    %edy = arith.select %fol, %placed#1, %down#1 : i64
    %top = layout.load %v, @shw_view::@top : !llvm.ptr -> i64
    %toff = layout.load %v, @shw_view::@top_off : !llvm.ptr -> i64

    //--- slots: the placed lines move, the others empty
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sp = func.call @slot(%v, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %sq = layout.load %sp, @shw_slot::@seq : !llvm.ptr -> i64
      %ge = arith.cmpi sge, %sq, %top : i64
      %lt = arith.cmpi slt, %sq, %bottom : i64
      %in = arith.andi %ge, %lt : i1
      scf.if %in {
        %ny = layout.load %sp, @shw_slot::@ny : !llvm.ptr -> i64
        func.call @place(%v, %sp, %ny) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        %used = arith.cmpi sge, %sq, %c0 : i64
        scf.if %used {
          func.call @hide(%v, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      }
    }

    //--- the editor block below the last line
    scf.if %idle {
      %a = llvm.call @scene_set_origin(%sc, %iep, %pad, %edy) : (!llvm.ptr, i64, i64, i64) -> i64
      %b = llvm.call @scene_set_origin(%sc, %ied, %x0, %edy) : (!llvm.ptr, i64, i64, i64) -> i64
      %fon = arith.cmpi ne, %focus, %c0 : i64
      scf.if %fon {
        %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
        %l = llvm.call @scene_text_layout(%sc, %ied) : (!llvm.ptr, i64) -> !llvm.ptr
        %cur = layout.load %v, @shw_view::@ed_cur : !llvm.ptr -> i64
        %e = llvm.call @text_layout_caret(%l, %cur, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %cx = func.call @ld(%out, %c0) : (!llvm.ptr, i64) -> i64
        %cy = func.call @ld(%out, %c1) : (!llvm.ptr, i64) -> i64
        %ch = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %e, %c0 : i64
        %xx = arith.addi %x0, %cx : i64
        %yy = arith.addi %edy, %cy : i64
        %txs = layout.constant @TH_SP_XXS
        %cw0 = arith.muli %txs, %scale : i64
        %cw = arith.select %ok, %cw0, %c0 : i64
        %d = llvm.call @scene_set_rect(%sc, %icr, %xx, %yy, %cw, %ch) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      } else {
        %d = llvm.call @scene_set_rect(%sc, %icr, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      }
      scf.if %cshow {
        %cy = arith.addi %edy, %heights#0 : i64
        %d = llvm.call @scene_set_origin(%sc, %icp, %x0, %cy) : (!llvm.ptr, i64, i64, i64) -> i64
      }
    }

    //--- the pointer's points become the selection's anchor and focus
    %pp = arith.cmpi ne, %ppon, %c0 : i64
    %pa:2 = scf.if %pp -> (i64, i64) {
      %h:2 = func.call @hit(%v, %ppx, %ppy) : (!llvm.ptr, i64, i64) -> (i64, i64)
      scf.yield %h#0, %h#1 : i64, i64
    } else {
      scf.yield %m1, %c0 : i64, i64
    }
    %pd = arith.cmpi ne, %pdon, %c0 : i64
    %pb:2 = scf.if %pd -> (i64, i64) {
      %h:2 = func.call @hit(%v, %pdx, %pdy) : (!llvm.ptr, i64, i64) -> (i64, i64)
      scf.yield %h#0, %h#1 : i64, i64
    } else {
      scf.yield %m1, %c0 : i64, i64
    }
    %gotp = arith.cmpi sge, %pa#0, %c0 : i64
    %gotd = arith.cmpi sge, %pb#0, %c0 : i64
    %pts = arith.ori %gotp, %gotd : i1
    %selv:5 = scf.if %pts -> (i64, i64, i64, i64, i64) {
      func.call @lock(%w) : (!llvm.ptr) -> ()
      scf.if %gotp {
        layout.store %c1, %w, @shwin::@sel : i64, !llvm.ptr
        layout.store %pa#0, %w, @shwin::@sa_seq : i64, !llvm.ptr
        layout.store %pa#1, %w, @shwin::@sa_off : i64, !llvm.ptr
        layout.store %pa#0, %w, @shwin::@sb_seq : i64, !llvm.ptr
        layout.store %pa#1, %w, @shwin::@sb_off : i64, !llvm.ptr
      }
      scf.if %gotd {
        layout.store %pb#0, %w, @shwin::@sb_seq : i64, !llvm.ptr
        layout.store %pb#1, %w, @shwin::@sb_off : i64, !llvm.ptr
      }
      %a = layout.load %w, @shwin::@sel : !llvm.ptr -> i64
      %b = layout.load %w, @shwin::@sa_seq : !llvm.ptr -> i64
      %cc = layout.load %w, @shwin::@sa_off : !llvm.ptr -> i64
      %d = layout.load %w, @shwin::@sb_seq : !llvm.ptr -> i64
      %e = layout.load %w, @shwin::@sb_off : !llvm.ptr -> i64
      func.call @unlock(%w) : (!llvm.ptr) -> ()
      scf.yield %a, %b, %cc, %d, %e : i64, i64, i64, i64, i64
    } else {
      scf.yield %sel0, %sas0, %sao0, %sbs0, %sbo0 : i64, i64, i64, i64, i64
    }
    // Ordered (a, b); empty: no selection.
    %fwd = func.call @pos_le(%selv#1, %selv#2, %selv#3, %selv#4) : (i64, i64, i64, i64) -> i1
    %as = arith.select %fwd, %selv#1, %selv#3 : i64
    %ao2 = arith.select %fwd, %selv#2, %selv#4 : i64
    %bs = arith.select %fwd, %selv#3, %selv#1 : i64
    %bo = arith.select %fwd, %selv#4, %selv#2 : i64
    %seton = arith.cmpi ne, %selv#0, %c0 : i64
    %sames = arith.cmpi eq, %as, %bs : i64
    %sameo = arith.cmpi eq, %ao2, %bo : i64
    %same = arith.andi %sames, %sameo : i1
    %nsame = arith.xori %same, %t : i1
    %selon = arith.andi %seton, %nsame : i1
    scf.for %q = %top to %bottom step %c1 : i64 {
      %sp = func.call @slot(%v, %q) : (!llvm.ptr, i64) -> !llvm.ptr
      %len = layout.load %sp, @shw_slot::@len : !llvm.ptr -> i64
      %ge = arith.cmpi sge, %q, %as : i64
      %le2 = arith.cmpi sle, %q, %bs : i64
      %inr = arith.andi %ge, %le2 : i1
      %on = arith.andi %selon, %inr : i1
      %isa = arith.cmpi eq, %q, %as : i64
      %isb = arith.cmpi eq, %q, %bs : i64
      %s0 = arith.select %isa, %ao2, %c0 : i64
      %e0 = arith.select %isb, %bo, %len : i64
      %ss = arith.select %on, %s0, %c0 : i64
      %se = arith.select %on, %e0, %c0 : i64
      %osa = layout.load %sp, @shw_slot::@sa : !llvm.ptr -> i64
      %osb = layout.load %sp, @shw_slot::@sb : !llvm.ptr -> i64
      %d0 = arith.cmpi ne, %osa, %ss : i64
      %d1 = arith.cmpi ne, %osb, %se : i64
      %dif = arith.ori %d0, %d1 : i1
      scf.if %dif {
        %it = layout.load %sp, @shw_slot::@id_text : !llvm.ptr -> i64
        %x = llvm.call @scene_set_selection(%sc, %it, %ss, %se, %selc) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        layout.store %ss, %sp, @shw_slot::@sa : i64, !llvm.ptr
        layout.store %se, %sp, @shw_slot::@sb : i64, !llvm.ptr
      }
    }

    //--- the resolved scroll state back, unless it was set meanwhile
    %ah = arith.subi %hh, %pad : i64
    %ah2 = arith.subi %ah, %pad : i64
    %rows = arith.divsi %ah2, %lh : i64
    %pg0 = arith.subi %rows, %c1 : i64
    %page = arith.maxsi %pg0, %c1 : i64
    %folv = arith.extui %fol : i1 to i64
    func.call @lock(%w) : (!llvm.ptr) -> ()
    layout.store %page, %w, @shwin::@page : i64, !llvm.ptr
    %sg = layout.load %w, @shwin::@sgen : !llvm.ptr -> i64
    %keep = arith.cmpi eq, %sg, %sgen : i64
    scf.if %keep {
      layout.store %folv, %w, @shwin::@follow : i64, !llvm.ptr
      layout.store %top, %w, @shwin::@top : i64, !llvm.ptr
      layout.store %toff, %w, @shwin::@top_off : i64, !llvm.ptr
    }
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  //===-- the window's model (hub task, runner) ------------------------------===//

  func.func @shw_win_new() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @shwin
    %w = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %no = llvm.icmp "eq" %w, %z : !llvm.ptr
    cf.cond_br %no, ^out(%z : !llvm.ptr), ^ring
  ^ring:
    %r = layout.addr %w, @shwin::@ring : !llvm.ptr
    %nb = layout.constant @SHW_RING_BYTES
    %nl = layout.constant @SHW_RING_LINES
    %e = func.call @shw_ring_init(%r, %nb, %nl) : (!llvm.ptr, i64, i64) -> i64
    %bad = arith.cmpi slt, %e, %c0 : i64
    cf.cond_br %bad, ^undo, ^init
  ^undo:
    llvm.call @free(%w) : (!llvm.ptr) -> ()
    cf.br ^out(%z : !llvm.ptr)
  ^init:
    %wk = layout.addr %w, @shwin::@wake : !llvm.ptr
    %jw = layout.addr %w, @shwin::@jwake : !llvm.ptr
    %dr = layout.addr %w, @shwin::@drain : !llvm.ptr
    %rd = layout.addr %w, @shwin::@ready : !llvm.ptr
    llvm.call @wait_init(%wk) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%jw) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%dr) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%rd) : (!llvm.ptr) -> ()
    layout.store %c1, %w, @shwin::@refs : i64, !llvm.ptr
    layout.store %m1, %w, @shwin::@win : i64, !llvm.ptr
    layout.store %c1, %w, @shwin::@follow : i64, !llvm.ptr
    layout.store %m1, %w, @shwin::@comp_gen : i64, !llvm.ptr
    %cl = layout.addr %w, @shwin::@client : !llvm.ptr
    %fsz = work.fn_addr @c_size
    %fk = work.fn_addr @c_key
    %ft = work.fn_addr @c_text
    %fp = work.fn_addr @c_pointer
    %ff = work.fn_addr @c_focus
    %fs = work.fn_addr @c_scheme
    %fc = work.fn_addr @c_close
    layout.store %fsz, %cl, @desk_client::@size : !llvm.ptr, !llvm.ptr
    layout.store %fk, %cl, @desk_client::@key : !llvm.ptr, !llvm.ptr
    layout.store %ft, %cl, @desk_client::@text : !llvm.ptr, !llvm.ptr
    layout.store %fp, %cl, @desk_client::@pointer : !llvm.ptr, !llvm.ptr
    layout.store %ff, %cl, @desk_client::@focus : !llvm.ptr, !llvm.ptr
    layout.store %fs, %cl, @desk_client::@scheme : !llvm.ptr, !llvm.ptr
    layout.store %fc, %cl, @desk_client::@close : !llvm.ptr, !llvm.ptr
    cf.br ^out(%w : !llvm.ptr)
  ^out(%res: !llvm.ptr):
    return %res : !llvm.ptr
  }

  func.func @shw_win_free(%w: !llvm.ptr) {
    %r = layout.addr %w, @shwin::@ring : !llvm.ptr
    func.call @shw_ring_fini(%r) : (!llvm.ptr) -> ()
    %cq = layout.load %w, @shwin::@creq : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%cq) : (!llvm.ptr) -> ()
    %rl = layout.load %w, @shwin::@run_line : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%rl) : (!llvm.ptr) -> ()
    llvm.call @free(%w) : (!llvm.ptr) -> ()
    return
  }

  func.func @shw_win_ring(%w: !llvm.ptr) -> !llvm.ptr {
    %r = layout.addr %w, @shwin::@ring : !llvm.ptr
    return %r : !llvm.ptr
  }

  // Drops a reference (the view task's, a waiting opener's); the last
  // frees the record.
  func.func private @put(%w: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %w, @shwin::@refs : !llvm.ptr
    %o = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %o, %c1 : i64
    scf.if %last {
      func.call @shw_win_free(%w) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @title(%w: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %win = layout.load %w, @shwin::@win atomic acquire : !llvm.ptr -> i64
    %open = arith.cmpi sge, %win, %c0 : i64
    scf.if %open {
      %r = llvm.call @desk_window_title(%win, %p, %n) : (i64, !llvm.ptr, i64) -> i64
    }
    return
  }

  // Scroll by rows (negative: back), resolved by the next frame.
  func.func @shw_scroll(%w: !llvm.ptr, %rows: i64) {
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %d = layout.load %w, @shwin::@sdelta : !llvm.ptr -> i64
    %d1 = arith.addi %d, %rows : i64
    layout.store %d1, %w, @shwin::@sdelta : i64, !llvm.ptr
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %b = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %b) : (!llvm.ptr, i64) -> ()
    return
  }

  // An absolute scroll position (lock held): following the end, or the
  // top of the oldest line kept.
  func.func private @scroll_set(%w: !llvm.ptr, %follow: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = layout.addr %w, @shwin::@ring : !llvm.ptr
    %f = layout.load %r, @shw_ring::@first : !llvm.ptr -> i64
    layout.store %follow, %w, @shwin::@follow : i64, !llvm.ptr
    layout.store %f, %w, @shwin::@top : i64, !llvm.ptr
    layout.store %c0, %w, @shwin::@top_off : i64, !llvm.ptr
    layout.store %c0, %w, @shwin::@sdelta : i64, !llvm.ptr
    %g = layout.load %w, @shwin::@sgen : !llvm.ptr -> i64
    %g1 = arith.addi %g, %c1 : i64
    layout.store %g1, %w, @shwin::@sgen : i64, !llvm.ptr
    return
  }

  // Shift + Home / End.
  func.func private @scroll_abs(%w: !llvm.ptr, %follow: i64) {
    func.call @lock(%w) : (!llvm.ptr) -> ()
    func.call @scroll_set(%w, %follow) : (!llvm.ptr, i64) -> ()
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %b = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %b) : (!llvm.ptr, i64) -> ()
    return
  }

  // Ctrl-L: the lines so far leave the view (scrolling back shows them);
  // a line still being written stays.
  func.func @shw_clear(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = layout.addr %w, @shwin::@ring : !llvm.ptr
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %e = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
    %o = layout.load %r, @shw_ring::@open : !llvm.ptr -> i64
    %m = arith.subi %e, %o : i64
    layout.store %m, %w, @shwin::@mark : i64, !llvm.ptr
    layout.store %c0, %w, @shwin::@sel : i64, !llvm.ptr
    func.call @scroll_set(%w, %c1) : (!llvm.ptr, i64) -> ()
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %b = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %b) : (!llvm.ptr, i64) -> ()
    return
  }

  // The session's line editor while a line can be edited (lock held),
  // else null.
  func.func private @editor(%w: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %st = layout.load %w, @shwin::@state : !llvm.ptr -> i64
    %idle = layout.constant @SHW_S_IDLE
    %is = arith.cmpi eq, %st, %idle : i64
    %s = layout.load %w, @shwin::@session : !llvm.ptr -> !llvm.ptr
    %hs = llvm.icmp "ne" %s, %z : !llvm.ptr
    %ok = arith.andi %is, %hs : i1
    %le = scf.if %ok -> (!llvm.ptr) {
      %e = llvm.call @sh_session_editor(%s) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %e : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %le : !llvm.ptr
  }

  // After an edit (lock held): a new editor generation (hiding the
  // completion list), the view back at the end.
  func.func private @edited(%w: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %g = layout.load %w, @shwin::@ed_gen : !llvm.ptr -> i64
    %g1 = arith.addi %g, %c1 : i64
    layout.store %g1, %w, @shwin::@ed_gen : i64, !llvm.ptr
    func.call @scroll_set(%w, %c1) : (!llvm.ptr, i64) -> ()
    return
  }

  // One editing action (LE_*) on the line.
  func.func private @act(%w: !llvm.ptr, %a: i64) {
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %le = func.call @editor(%w) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %le, %z : !llvm.ptr
    scf.if %has {
      %r = llvm.call @le_action(%le, %a) : (!llvm.ptr, i64) -> i64
      func.call @edited(%w) : (!llvm.ptr) -> ()
    }
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %b = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %b) : (!llvm.ptr, i64) -> ()
    return
  }

  // Text at the cursor: control bytes become spaces (a pasted newline
  // does not run anything).
  func.func private @insert(%w: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sp = arith.constant 32 : i8
    %del = arith.constant 127 : i8
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %ctl = arith.cmpi ult, %b, %sp : i8
      %isd = arith.cmpi eq, %b, %del : i8
      %x = arith.ori %ctl, %isd : i1
      scf.if %x {
        llvm.store %sp, %q : i8, !llvm.ptr
      }
    }
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %le = func.call @editor(%w) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %le, %z : !llvm.ptr
    scf.if %has {
      %r = llvm.call @le_insert(%le, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @edited(%w) : (!llvm.ptr) -> ()
    }
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %b = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %b) : (!llvm.ptr, i64) -> ()
    return
  }

  // Return: the line becomes a block's command line and goes to the
  // runner; keys go to the session until it ends.
  func.func private @submit(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %le = func.call @editor(%w) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %le, %z : !llvm.ptr
    %buf = scf.if %has -> (!llvm.ptr) {
      %n = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
      %cap = arith.maxsi %n, %c1 : i64
      %b = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %b, %z : !llvm.ptr
      scf.if %got {
        %txt = llvm.call @le_text(%le) : (!llvm.ptr) -> !llvm.ptr
        %y = llvm.call @memcpy(%b, %txt, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %r = layout.addr %w, @shwin::@ring : !llvm.ptr
        %kc = layout.constant @SHW_L_CMD
        %sq = func.call @shw_ring_line(%r, %kc, %b, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        layout.store %b, %w, @shwin::@run_line : !llvm.ptr, !llvm.ptr
        layout.store %n, %w, @shwin::@run_len : i64, !llvm.ptr
        %run = layout.constant @SHW_S_RUNNING
        layout.store %run, %w, @shwin::@state atomic release : i64, !llvm.ptr
        func.call @edited(%w) : (!llvm.ptr) -> ()
      }
      scf.yield %b : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    %n2 = layout.load %w, @shwin::@run_len : !llvm.ptr -> i64
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %go = llvm.icmp "ne" %buf, %z : !llvm.ptr
    scf.if %go {
      %some = arith.cmpi sgt, %n2, %c0 : i64
      scf.if %some {
        func.call @title(%w, %buf, %n2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      %j = layout.constant @SHW_J_RUN
      func.call @jask(%w, %j) : (!llvm.ptr, i64) -> ()
      %b = layout.constant @SHW_R_DRAW
      func.call @ask(%w, %b) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Replaces the line's bytes [start, cursor) by p[0, n) (lock held).
  func.func private @replace_word(%le: !llvm.ptr, %start: i64, %p: !llvm.ptr, %n: i64) {
    %bs = layout.constant @LE_BACKSPACE
    %x = scf.while (%go = %bs) : (i64) -> i64 {
      %cur = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
      %more = arith.cmpi sgt, %cur, %start : i64
      %moved = scf.if %more -> (i1) {
        %r = llvm.call @le_action(%le, %go) : (!llvm.ptr, i64) -> i64
        %c2 = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
        %m = arith.cmpi slt, %c2, %cur : i64
        scf.yield %m : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%moved) %go : i64
    } do {
    ^bb0(%go: i64):
      scf.yield %go : i64
    }
    %r = llvm.call @le_insert(%le, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  // Tab: the next candidate of the list shown, else a completion query
  // for the runner.
  func.func private @tab(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %le = func.call @editor(%w) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %le, %z : !llvm.ptr
    %busy = layout.load %w, @shwin::@comp_busy : !llvm.ptr -> i64
    %free = arith.cmpi eq, %busy, %c0 : i64
    %ok = arith.andi %has, %free : i1
    %ask = scf.if %ok -> (i1) {
      %cn = layout.load %w, @shwin::@comp_n : !llvm.ptr -> i64
      %cg = layout.load %w, @shwin::@comp_gen : !llvm.ptr -> i64
      %eg = layout.load %w, @shwin::@ed_gen : !llvm.ptr -> i64
      %many = arith.cmpi sgt, %cn, %c1 : i64
      %cur = arith.cmpi eq, %cg, %eg : i64
      %cycle = arith.andi %many, %cur : i1
      %q = scf.if %cycle -> (i1) {
        %sel = layout.load %w, @shwin::@comp_sel : !llvm.ptr -> i64
        %s1 = arith.addi %sel, %c1 : i64
        %ns = arith.remsi %s1, %cn : i64
        %off = layout.load %w, @shwin::@comp_off[%ns] : !llvm.ptr -> i64
        %len = layout.load %w, @shwin::@comp_clen[%ns] : !llvm.ptr -> i64
        %cb = layout.addr %w, @shwin::@comp_buf : !llvm.ptr
        %cp = llvm.getelementptr %cb[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %st = layout.load %w, @shwin::@comp_start : !llvm.ptr -> i64
        func.call @replace_word(%le, %st, %cp, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        layout.store %ns, %w, @shwin::@comp_sel : i64, !llvm.ptr
        func.call @edited(%w) : (!llvm.ptr) -> ()
        %g = layout.load %w, @shwin::@ed_gen : !llvm.ptr -> i64
        layout.store %g, %w, @shwin::@comp_gen : i64, !llvm.ptr
        %f = arith.constant false
        scf.yield %f : i1
      } else {
        // The query's copy of the line (the runner's until it is done).
        %n = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
        %cap = arith.maxsi %n, %c1 : i64
        %old = layout.load %w, @shwin::@creq : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%old) : (!llvm.ptr) -> ()
        %b = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
        layout.store %b, %w, @shwin::@creq : !llvm.ptr, !llvm.ptr
        %got = llvm.icmp "ne" %b, %z : !llvm.ptr
        scf.if %got {
          %txt = llvm.call @le_text(%le) : (!llvm.ptr) -> !llvm.ptr
          %y = llvm.call @memcpy(%b, %txt, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %cur2 = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
          layout.store %n, %w, @shwin::@creq_len : i64, !llvm.ptr
          layout.store %cur2, %w, @shwin::@creq_cur : i64, !llvm.ptr
          layout.store %eg, %w, @shwin::@creq_gen : i64, !llvm.ptr
          layout.store %c1, %w, @shwin::@comp_busy : i64, !llvm.ptr
        }
        scf.yield %got : i1
      }
      scf.yield %q : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    scf.if %ask {
      %j = layout.constant @SHW_J_COMPLETE
      func.call @jask(%w, %j) : (!llvm.ptr, i64) -> ()
    }
    %b = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %b) : (!llvm.ptr, i64) -> ()
    return
  }

  // Escape: the completion list goes.
  func.func private @comp_hide(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    func.call @lock(%w) : (!llvm.ptr) -> ()
    layout.store %c0, %w, @shwin::@comp_n : i64, !llvm.ptr
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %b = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %b) : (!llvm.ptr, i64) -> ()
    return
  }

  // The selection's text (lines joined by newlines) to the clipboard.
  func.func @shw_copy(%w: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %enomem = arith.constant -12 : i64
    %enodata = arith.constant -61 : i64
    %nl = arith.constant 10 : i8
    %r = layout.addr %w, @shwin::@ring : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %sel = layout.load %w, @shwin::@sel : !llvm.ptr -> i64
    %s0 = layout.load %w, @shwin::@sa_seq : !llvm.ptr -> i64
    %o0 = layout.load %w, @shwin::@sa_off : !llvm.ptr -> i64
    %s1 = layout.load %w, @shwin::@sb_seq : !llvm.ptr -> i64
    %o1 = layout.load %w, @shwin::@sb_off : !llvm.ptr -> i64
    %fwd = func.call @pos_le(%s0, %o0, %s1, %o1) : (i64, i64, i64, i64) -> i1
    %as0 = arith.select %fwd, %s0, %s1 : i64
    %ao0 = arith.select %fwd, %o0, %o1 : i64
    %bs0 = arith.select %fwd, %s1, %s0 : i64
    %bo = arith.select %fwd, %o1, %o0 : i64
    %first = layout.load %r, @shw_ring::@first : !llvm.ptr -> i64
    %end = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
    %gone = arith.cmpi slt, %as0, %first : i64
    %as = arith.maxsi %as0, %first : i64
    %ao = arith.select %gone, %c0, %ao0 : i64
    %e1 = arith.subi %end, %c1 : i64
    %bs = arith.minsi %bs0, %e1 : i64
    %on = arith.cmpi ne, %sel, %c0 : i64
    %ordered = func.call @pos_le(%as, %ao, %bs, %bo) : (i64, i64, i64, i64) -> i1
    %ok = arith.andi %on, %ordered : i1
    // Bytes: each line's part, a newline between lines.
    %total = scf.if %ok -> (i64) {
      %t = scf.for %q = %as to %bs step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %k = func.call @shw_ring_info(%r, %q, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %l = llvm.load %lenp : !llvm.ptr -> i64
        %isa = arith.cmpi eq, %q, %as : i64
        %from = arith.select %isa, %ao, %c0 : i64
        %part = arith.subi %l, %from : i64
        %p0 = arith.maxsi %part, %c0 : i64
        %a1 = arith.addi %acc, %p0 : i64
        %a2 = arith.addi %a1, %c1 : i64
        scf.yield %a2 : i64
      }
      %isa = arith.cmpi eq, %bs, %as : i64
      %from = arith.select %isa, %ao, %c0 : i64
      %last = arith.subi %bo, %from : i64
      %l0 = arith.maxsi %last, %c0 : i64
      %tt = arith.addi %t, %l0 : i64
      scf.yield %tt : i64
    } else {
      scf.yield %c0 : i64
    }
    %some = arith.cmpi sgt, %total, %c0 : i64
    %buf = scf.if %some -> (!llvm.ptr) {
      %b = llvm.call @alloc(%total) : (i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %b, %z : !llvm.ptr
      scf.if %got {
        %at = scf.for %q = %as to %bs step %c1 iter_args(%pos = %c0) -> (i64) : i64 {
          %isa = arith.cmpi eq, %q, %as : i64
          %from = arith.select %isa, %ao, %c0 : i64
          %d = llvm.getelementptr %b[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %room = arith.subi %total, %pos : i64
          %n = func.call @shw_ring_copy(%r, %q, %from, %d, %room) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %n0 = arith.maxsi %n, %c0 : i64
          %p1 = arith.addi %pos, %n0 : i64
          %dn = llvm.getelementptr %b[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %nl, %dn : i8, !llvm.ptr
          %p2 = arith.addi %p1, %c1 : i64
          scf.yield %p2 : i64
        }
        %isa = arith.cmpi eq, %bs, %as : i64
        %from = arith.select %isa, %ao, %c0 : i64
        %want = arith.subi %bo, %from : i64
        %d = llvm.getelementptr %b[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %n = func.call @shw_ring_copy(%r, %bs, %from, %d, %want) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      }
      scf.yield %b : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    cf.cond_br %some, ^have, ^out(%enodata : i64)
  ^have:
    %got = llvm.icmp "ne" %buf, %z : !llvm.ptr
    cf.cond_br %got, ^set, ^out(%enomem : i64)
  ^set:
    %res = llvm.call @clip_set(%buf, %total) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^out(%res : i64)
  ^out(%rv: i64):
    return %rv : i64
  }

  // The clipboard's text: into the line, or the running job's input.
  func.func private @paste(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @clip_len() : () -> i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    scf.if %some {
      %b = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %b, %z : !llvm.ptr
      scf.if %got {
        %m = llvm.call @clip_get(%b, %n) : (!llvm.ptr, i64) -> i64
        %ok = arith.cmpi sgt, %m, %c0 : i64
        scf.if %ok {
          %st = layout.load %w, @shwin::@state atomic acquire : !llvm.ptr -> i64
          %run = layout.constant @SHW_S_RUNNING
          %running = arith.cmpi eq, %st, %run : i64
          scf.if %running {
            %s = layout.load %w, @shwin::@session : !llvm.ptr -> !llvm.ptr
            %q = llvm.call @sh_session_input(%s, %b, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          } else {
            func.call @insert(%w, %b, %m) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
        }
        llvm.call @free(%b) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  //===-- the runner: lines and completion queries ---------------------------===//

  // The candidates of a completion pipe, to its end of stream: the first
  // ones while they fit (SHW_COMP_MAX of them, SHW_COMP_BYTES of list)
  // are kept in list two spaces apart (offs / lens: each one's place),
  // and every one narrows the common prefix, so the count and the prefix
  // hold over all of them, not only those kept.  out: {kept, list bytes,
  // total, prefix bytes of the first candidate (0 when it was not kept,
  // so nothing is inserted)}; returns the total.  scratch: REC_MAX bytes.
  // O(candidates x prefix).
  func.func @shw_comp_collect(%pipe: !llvm.ptr, %scratch: !llvm.ptr, %list: !llvm.ptr, %offs: !llvm.ptr, %lens: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %recmax = layout.constant @REC_MAX
    %recline = layout.constant @REC_LINE
    %cmax = layout.constant @SHW_COMP_MAX
    %cbytes = layout.constant @SHW_COMP_BYTES
    %plen = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r:5 = scf.while (%k = %c0, %at = %c0, %tot = %c0, %pre = %c0, %full = %c0) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %ty = llvm.call @pipe_get(%pipe, %scratch, %recmax, %plen) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %isl = arith.cmpi eq, %ty, %recline : i64
      scf.condition(%isl) %k, %at, %tot, %pre, %full : i64, i64, i64, i64, i64
    } do {
    ^bb0(%k: i64, %at: i64, %tot: i64, %pre: i64, %full: i64):
      %n = llvm.load %plen : !llvm.ptr -> i64
      %first = arith.cmpi eq, %tot, %c0 : i64
      // The common prefix of list[0, pre) and this candidate.
      %lim = arith.minsi %pre, %n : i64
      %m = scf.while (%j = %c0) : (i64) -> i64 {
        %in = arith.cmpi slt, %j, %lim : i64
        %eq = scf.if %in -> (i1) {
          %pa = llvm.getelementptr %list[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pb = llvm.getelementptr %scratch[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %va = llvm.load %pa : !llvm.ptr -> i8
          %vb = llvm.load %pb : !llvm.ptr -> i8
          %e = arith.cmpi eq, %va, %vb : i8
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%eq) %j : i64
      } do {
      ^bb0(%j: i64):
        %j1 = arith.addi %j, %c1 : i64
        scf.yield %j1 : i64
      }
      %sep = arith.cmpi sgt, %k, %c0 : i64
      %sepn = arith.select %sep, %c2, %c0 : i64
      %need0 = arith.addi %at, %sepn : i64
      %need = arith.addi %need0, %n : i64
      %fits = arith.cmpi sle, %need, %cbytes : i64
      %room = arith.cmpi slt, %k, %cmax : i64
      %open = arith.cmpi eq, %full, %c0 : i64
      %t0 = arith.andi %fits, %room : i1
      %take = arith.andi %t0, %open : i1
      %nk:3 = scf.if %take -> (i64, i64, i64) {
        scf.if %sep {
          %sp = llvm.mlir.addressof @s_sep : !llvm.ptr
          %d = llvm.getelementptr %list[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %y = llvm.call @memcpy(%d, %sp, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %d = llvm.getelementptr %list[%need0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %y = llvm.call @memcpy(%d, %scratch, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %po = llvm.getelementptr %offs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pl = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %need0, %po : i64, !llvm.ptr
        llvm.store %n, %pl : i64, !llvm.ptr
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1, %need, %c0 : i64, i64, i64
      } else {
        scf.yield %k, %at, %c1 : i64, i64, i64
      }
      // The first candidate sets the prefix (all of it when kept).
      %fp = arith.select %take, %n, %c0 : i64
      %pre1 = arith.select %first, %fp, %m : i64
      %tot1 = arith.addi %tot, %c1 : i64
      scf.yield %nk#0, %nk#1, %tot1, %pre1, %nk#2 : i64, i64, i64, i64, i64
    }
    llvm.store %r#0, %out : i64, !llvm.ptr
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r#1, %o1 : i64, !llvm.ptr
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r#2, %o2 : i64, !llvm.ptr
    %o3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r#3, %o3 : i64, !llvm.ptr
    return %r#2 : i64
  }

  // A completion query for the copy Tab made; the result applies to the
  // line only if it was not edited meanwhile: one candidate completes
  // the word (and a space), several insert their common prefix and show
  // the list.
  func.func private @complete(%w: !llvm.ptr, %scratch: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %w, @shwin::@session : !llvm.ptr -> !llvm.ptr
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %line = layout.load %w, @shwin::@creq : !llvm.ptr -> !llvm.ptr
    %len = layout.load %w, @shwin::@creq_len : !llvm.ptr -> i64
    %cur = layout.load %w, @shwin::@creq_cur : !llvm.ptr -> i64
    %gen = layout.load %w, @shwin::@creq_gen : !llvm.ptr -> i64
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %cmax = layout.constant @SHW_COMP_MAX
    %cbytes = layout.constant @SHW_COMP_BYTES
    %csz = layout.size @sh_completion
    %c = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %list = llvm.alloca %cbytes x i8 : (i64) -> !llvm.ptr
    %offs = llvm.alloca %cmax x i64 : (i64) -> !llvm.ptr
    %lens = llvm.alloca %cmax x i64 : (i64) -> !llvm.ptr
    %q = llvm.call @sh_session_complete(%s, %line, %len, %cur, %c) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %qok = arith.cmpi eq, %q, %c0 : i64
    scf.if %qok {
      %pipe = layout.load %c, @sh_completion::@pipe : !llvm.ptr -> !llvm.ptr
      %start = layout.load %c, @sh_completion::@start : !llvm.ptr -> i64
      %res = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      %tot = func.call @shw_comp_collect(%pipe, %scratch, %list, %offs, %lens, %res) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %rk = llvm.load %res : !llvm.ptr -> i64
      %pb = llvm.getelementptr %res[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %rb = llvm.load %pb : !llvm.ptr -> i64
      %pp = llvm.getelementptr %res[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %rp = llvm.load %pp : !llvm.ptr -> i64
      llvm.call @sh_completion_end(%c) : (!llvm.ptr) -> ()
      // Apply.
      func.call @lock(%w) : (!llvm.ptr) -> ()
      %le = func.call @editor(%w) : (!llvm.ptr) -> !llvm.ptr
      %hle = llvm.icmp "ne" %le, %z : !llvm.ptr
      %eg = layout.load %w, @shwin::@ed_gen : !llvm.ptr -> i64
      %same = arith.cmpi eq, %eg, %gen : i64
      %apply = arith.andi %hle, %same : i1
      %word = arith.subi %cur, %start : i64
      %one0 = arith.cmpi eq, %tot, %c1 : i64
      %kept = arith.cmpi eq, %rk, %c1 : i64
      %one = arith.andi %one0, %kept : i1
      %many = arith.cmpi sgt, %tot, %c1 : i64
      %a1 = arith.andi %apply, %one : i1
      scf.if %a1 {
        %rest0 = arith.subi %rb, %word : i64
        %rest = arith.maxsi %rest0, %c0 : i64
        %p = llvm.getelementptr %list[%word] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = llvm.call @le_insert(%le, %p, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %spc = llvm.mlir.addressof @s_space : !llvm.ptr
        %x2 = llvm.call @le_insert(%le, %spc, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        func.call @edited(%w) : (!llvm.ptr) -> ()
      }
      %an = arith.andi %apply, %many : i1
      scf.if %an {
        %grow = arith.cmpi sgt, %rp, %word : i64
        scf.if %grow {
          %rest = arith.subi %rp, %word : i64
          %p = llvm.getelementptr %list[%word] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %x = llvm.call @le_insert(%le, %p, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        }
        func.call @edited(%w) : (!llvm.ptr) -> ()
        %cb = layout.addr %w, @shwin::@comp_buf : !llvm.ptr
        %y = llvm.call @memcpy(%cb, %list, %rb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.for %i = %c0 to %rk step %c1 : i64 {
          %po = llvm.getelementptr %offs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %pl = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %o = llvm.load %po : !llvm.ptr -> i64
          %l = llvm.load %pl : !llvm.ptr -> i64
          layout.store %o, %w, @shwin::@comp_off[%i] : i64, !llvm.ptr
          layout.store %l, %w, @shwin::@comp_clen[%i] : i64, !llvm.ptr
        }
        %m1 = arith.constant -1 : i64
        layout.store %rk, %w, @shwin::@comp_n : i64, !llvm.ptr
        layout.store %rb, %w, @shwin::@comp_len : i64, !llvm.ptr
        layout.store %m1, %w, @shwin::@comp_sel : i64, !llvm.ptr
        layout.store %start, %w, @shwin::@comp_start : i64, !llvm.ptr
        %g = layout.load %w, @shwin::@ed_gen : !llvm.ptr -> i64
        layout.store %g, %w, @shwin::@comp_gen : i64, !llvm.ptr
      }
      layout.store %c0, %w, @shwin::@comp_busy : i64, !llvm.ptr
      func.call @unlock(%w) : (!llvm.ptr) -> ()
    } else {
      func.call @lock(%w) : (!llvm.ptr) -> ()
      layout.store %c0, %w, @shwin::@comp_busy : i64, !llvm.ptr
      func.call @unlock(%w) : (!llvm.ptr) -> ()
    }
    %b = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %b) : (!llvm.ptr, i64) -> ()
    return
  }

  // Runs the submitted line; its output is in the ring before its status.
  func.func private @run_one(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %w, @shwin::@session : !llvm.ptr -> !llvm.ptr
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %line = layout.load %w, @shwin::@run_line : !llvm.ptr -> !llvm.ptr
    %n = layout.load %w, @shwin::@run_len : !llvm.ptr -> i64
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %has = llvm.icmp "ne" %line, %z : !llvm.ptr
    scf.if %has {
      %st = llvm.call @sh_session_run(%s, %line, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      // Every byte the session wrote reaches the ring first.
      %target = layout.load %s, @sh_session::@written atomic acquire : !llvm.ptr -> i64
      %dr = layout.addr %w, @shwin::@drain : !llvm.ptr
      %x = scf.while (%k = %c0) : (i64) -> i64 {
        llvm.call @wait_reset(%dr) : (!llvm.ptr) -> ()
        %got = layout.load %w, @shwin::@consumed atomic acquire : !llvm.ptr -> i64
        %gone = layout.load %w, @shwin::@read_done atomic acquire : !llvm.ptr -> i64
        %short = arith.cmpi slt, %got, %target : i64
        %alive = arith.cmpi eq, %gone, %c0 : i64
        %wait = arith.andi %short, %alive : i1
        scf.condition(%wait) %k : i64
      } do {
      ^bb0(%k: i64):
        %v = work.wait %dr
        scf.yield %k : i64
      }
      %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
      %ex = llvm.mlir.addressof @s_exit : !llvm.ptr
      %y = llvm.call @memcpy(%buf, %ex, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %d = llvm.getelementptr %buf[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c27 = arith.constant 27 : i64
      %nd = llvm.call @fmt_i64(%d, %c27, %st) : (!llvm.ptr, i64, i64) -> i64
      %tl = arith.addi %nd, %c5 : i64
      func.call @lock(%w) : (!llvm.ptr) -> ()
      %fail = arith.cmpi ne, %st, %c0 : i64
      scf.if %fail {
        %r = layout.addr %w, @shwin::@ring : !llvm.ptr
        %ks = layout.constant @SHW_L_STATUS
        %sq = func.call @shw_ring_line(%r, %ks, %buf, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      }
      layout.store %st, %w, @shwin::@status : i64, !llvm.ptr
      layout.store %z, %w, @shwin::@run_line : !llvm.ptr, !llvm.ptr
      %idle = layout.constant @SHW_S_IDLE
      layout.store %idle, %w, @shwin::@state atomic release : i64, !llvm.ptr
      %g = layout.load %w, @shwin::@ed_gen : !llvm.ptr -> i64
      %g1 = arith.addi %g, %c1 : i64
      layout.store %g1, %w, @shwin::@ed_gen : i64, !llvm.ptr
      func.call @unlock(%w) : (!llvm.ptr) -> ()
      llvm.call @free(%line) : (!llvm.ptr) -> ()
      %tt = llvm.mlir.addressof @s_title : !llvm.ptr
      func.call @title(%w, %tt, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %b = layout.constant @SHW_R_DRAW
      func.call @ask(%w, %b) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // The runner task: lines and completion queries in order, until the
  // window closes; then frees the session (cancelling its jobs and
  // ending the output pipe, the reader's end of stream).
  func.func private @runner(%w: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %jw = layout.addr %w, @shwin::@jwake : !llvm.ptr
    %rp = layout.addr %w, @shwin::@jreq : !llvm.ptr
    %bq = layout.constant @SHW_J_QUIT
    %brun = layout.constant @SHW_J_RUN
    %bcomp = layout.constant @SHW_J_COMPLETE
    %recmax = layout.constant @REC_MAX
    %scratch = llvm.call @alloc(%recmax) : (i64) -> !llvm.ptr
    cf.br ^loop
  ^loop:
    llvm.call @wait_reset(%jw) : (!llvm.ptr) -> ()
    %bits = llvm.atomicrmw xchg %rp, %c0 acq_rel : !llvm.ptr, i64
    %cl = layout.load %w, @shwin::@closing atomic acquire : !llvm.ptr -> i64
    %closing = arith.cmpi ne, %cl, %c0 : i64
    cf.cond_br %closing, ^quit, ^work
  ^work:
    %xc = arith.andi %bits, %bcomp : i64
    %doc = arith.cmpi ne, %xc, %c0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hs = llvm.icmp "ne" %scratch, %z : !llvm.ptr
    %comp = arith.andi %doc, %hs : i1
    scf.if %comp {
      func.call @complete(%w, %scratch) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    // Without the scratch buffer no query runs: the request is dropped.
    %true = arith.constant true
    %nos = arith.xori %hs, %true : i1
    %drop = arith.andi %doc, %nos : i1
    scf.if %drop {
      func.call @lock(%w) : (!llvm.ptr) -> ()
      layout.store %c0, %w, @shwin::@comp_busy : i64, !llvm.ptr
      func.call @unlock(%w) : (!llvm.ptr) -> ()
    }
    %xr = arith.andi %bits, %brun : i64
    %dor0 = arith.cmpi ne, %xr, %c0 : i64
    // Closed during the completion: the line is dropped (sh_session_end
    // refuses it anyway), the next look quits.
    %cl2 = layout.load %w, @shwin::@closing atomic acquire : !llvm.ptr -> i64
    %open2 = arith.cmpi eq, %cl2, %c0 : i64
    %dor = arith.andi %dor0, %open2 : i1
    scf.if %dor {
      func.call @run_one(%w) : (!llvm.ptr) -> ()
    }
    %none = arith.cmpi eq, %bits, %c0 : i64
    scf.if %none {
      %v = work.wait %jw
    }
    cf.br ^loop
  ^quit:
    // Unpublished under the lock first: readers of @session (the editor,
    // the test hooks) see null from now on.
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %s = layout.load %w, @shwin::@session : !llvm.ptr -> !llvm.ptr
    %zs = llvm.mlir.zero : !llvm.ptr
    layout.store %zs, %w, @shwin::@session : !llvm.ptr, !llvm.ptr
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %r = llvm.call @sh_session_free(%s) : (!llvm.ptr) -> i64
    llvm.call @free(%scratch) : (!llvm.ptr) -> ()
    layout.store %c1, %w, @shwin::@run_done atomic release : i64, !llvm.ptr
    %b = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %b) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // The reader task: the session's output into the ring until its end.
  func.func private @reader(%w: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nr = layout.constant @SHW_READ
    %buf = llvm.alloca %nr x i8 : (i64) -> !llvm.ptr
    %p = layout.load %w, @shwin::@pipe : !llvm.ptr -> !llvm.ptr
    %r = layout.addr %w, @shwin::@ring : !llvm.ptr
    %dr = layout.addr %w, @shwin::@drain : !llvm.ptr
    %cp = layout.addr %w, @shwin::@consumed : !llvm.ptr
    %bd = layout.constant @SHW_R_DRAW
    cf.br ^loop
  ^loop:
    %n = llvm.call @pipe_read(%p, %buf, %nr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %more = arith.cmpi sgt, %n, %c0 : i64
    cf.cond_br %more, ^put, ^end
  ^put:
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %k = func.call @shw_ring_put(%r, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %o = llvm.atomicrmw add %cp, %n acq_rel : !llvm.ptr, i64
    work.wake %dr, %c1
    func.call @ask(%w, %bd) : (!llvm.ptr, i64) -> ()
    cf.br ^loop
  ^end:
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    layout.store %c1, %w, @shwin::@read_done atomic release : i64, !llvm.ptr
    work.wake %dr, %c1
    func.call @ask(%w, %bd) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  //===-- the view task -------------------------------------------------------===//

  // Pending scene damage (a commit is due).
  func.func private @dirty(%v: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %sc = layout.load %v, @shw_view::@scene : !llvm.ptr -> !llvm.ptr
    %dm = layout.addr %sc, @scene::@damage : !llvm.ptr
    %n = layout.load %dm, @dirty::@count : !llvm.ptr -> i64
    %r = arith.cmpi ne, %n, %c0 : i64
    return %r : i1
  }

  func.func private @report_open(%e: i64) {
    %c0 = arith.constant 0 : i64
    %nl = arith.constant 10 : i8
    %m = llvm.mlir.addressof @msg_open : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %ne = arith.subi %c0, %e : i64
    llvm.call @putu64(%ne) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // Frees the views (the hub has no more use for them: the window closed).
  func.func private @drop_views(%w: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %v = layout.load %w, @shwin::@view : !llvm.ptr -> !llvm.ptr
    %nx = layout.load %w, @shwin::@next : !llvm.ptr -> !llvm.ptr
    layout.store %z, %w, @shwin::@view : !llvm.ptr, !llvm.ptr
    layout.store %z, %w, @shwin::@next : !llvm.ptr, !llvm.ptr
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %hv = llvm.icmp "ne" %v, %z : !llvm.ptr
    scf.if %hv {
      func.call @shw_view_free(%v) : (!llvm.ptr) -> ()
    }
    %hn = llvm.icmp "ne" %nx, %z : !llvm.ptr
    scf.if %hn {
      func.call @shw_view_free(%nx) : (!llvm.ptr) -> ()
    }
    return
  }

  // The window's task: makes the session (its history comes from the
  // store, so not in the opener's task), starts the reader and the
  // runner, opens the window, then draws frames on request until the
  // window closed and both tasks ended, and frees everything.
  func.func private @view_main(%w: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %enomem = arith.constant -12 : i64
    %true_c = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %ready = layout.addr %w, @shwin::@ready : !llvm.ptr
    %np = layout.constant @SHW_PIPE
    %pipe = llvm.call @pipe_create(%np) : (i64) -> !llvm.ptr
    %nopipe = llvm.icmp "eq" %pipe, %z : !llvm.ptr
    cf.cond_br %nopipe, ^fail(%enomem : i64), ^session
  ^session:
    %kw = layout.constant @SH_SESSION_WINDOW
    %s = llvm.call @sh_session_new(%kw, %pipe) : (i64, !llvm.ptr) -> !llvm.ptr
    %nos = llvm.icmp "eq" %s, %z : !llvm.ptr
    cf.cond_br %nos, ^nosession, ^tasks
  ^nosession:
    llvm.call @pipe_close_write(%pipe) : (!llvm.ptr) -> ()
    llvm.call @pipe_close_read(%pipe) : (!llvm.ptr) -> ()
    cf.br ^fail(%enomem : i64)
  ^tasks:
    layout.store %s, %w, @shwin::@session : !llvm.ptr, !llvm.ptr
    layout.store %pipe, %w, @shwin::@pipe : !llvm.ptr, !llvm.ptr
    %tr = work.spawn @reader(%w) interactive
    %notr = llvm.icmp "eq" %tr, %z : !llvm.ptr
    cf.cond_br %notr, ^noreader, ^runner
  ^noreader:
    %f0 = llvm.call @sh_session_free(%s) : (!llvm.ptr) -> i64
    llvm.call @pipe_close_read(%pipe) : (!llvm.ptr) -> ()
    cf.br ^fail(%enomem : i64)
  ^runner:
    layout.store %tr, %w, @shwin::@task_read : !llvm.ptr, !llvm.ptr
    %tj = work.spawn @runner(%w) interactive
    %notj = llvm.icmp "eq" %tj, %z : !llvm.ptr
    cf.cond_br %notj, ^norunner, ^open
  ^norunner:
    // The reader sees the end of stream once the session is gone.
    %f1 = llvm.call @sh_session_free(%s) : (!llvm.ptr) -> i64
    %j0 = work.join %tr
    cf.br ^fail(%enomem : i64)
  ^open:
    layout.store %tj, %w, @shwin::@task_run : !llvm.ptr, !llvm.ptr
    // A line to run at once (shellwin_open_line) is the first block.
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %il = layout.load %w, @shwin::@run_line : !llvm.ptr -> !llvm.ptr
    %ilen = layout.load %w, @shwin::@run_len : !llvm.ptr -> i64
    %init = llvm.icmp "ne" %il, %z : !llvm.ptr
    scf.if %init {
      %r = layout.addr %w, @shwin::@ring : !llvm.ptr
      %kc = layout.constant @SHW_L_CMD
      %sq = func.call @shw_ring_line(%r, %kc, %il, %ilen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    }
    %srun = layout.constant @SHW_S_RUNNING
    %sidle = layout.constant @SHW_S_IDLE
    %st = arith.select %init, %srun, %sidle : i64
    layout.store %st, %w, @shwin::@state atomic release : i64, !llvm.ptr
    %g = layout.load %w, @shwin::@ed_gen : !llvm.ptr -> i64
    %g1 = arith.addi %g, %c1 : i64
    layout.store %g1, %w, @shwin::@ed_gen : i64, !llvm.ptr
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    // The line runs only once the window is open: until then the runner
    // does not free it (the title below is copied from it), and the
    // runner's reset of the title at its end finds @win.
    %tt = llvm.mlir.addressof @s_title : !llvm.ptr
    %tp = llvm.select %init, %il, %tt : i1, !llvm.ptr
    %tl = arith.select %init, %ilen, %c5 : i64
    %app = llvm.mlir.addressof @s_app : !llvm.ptr
    %cl = layout.addr %w, @shwin::@client : !llvm.ptr
    %win = llvm.call @desk_window_open(%cl, %w, %app, %tp, %tl, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %opened = arith.cmpi sge, %win, %c0 : i64
    scf.if %opened {
      layout.store %win, %w, @shwin::@win atomic release : i64, !llvm.ptr
      %gp = llvm.mlir.addressof @shw_g : !llvm.ptr
      %gs = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %gl = layout.addr %gs, @shw_global::@lock : !llvm.ptr
      llvm.call @mutex_lock(%gl) : (!llvm.ptr) -> ()
      layout.store %w, %gs, @shw_global::@newest : !llvm.ptr, !llvm.ptr
      llvm.call @mutex_unlock(%gl) : (!llvm.ptr) -> ()
      scf.if %init {
        %j = layout.constant @SHW_J_RUN
        func.call @jask(%w, %j) : (!llvm.ptr, i64) -> ()
      }
      work.wake %ready, %c0
    } else {
      func.call @report_open(%win) : (i64) -> ()
      // The session's last use from this task precedes @closing (the
      // runner frees the session once it sees it).
      %x = llvm.call @sh_session_end(%s) : (!llvm.ptr) -> i1
      layout.store %c1, %w, @shwin::@closing atomic release : i64, !llvm.ptr
      %q = layout.constant @SHW_J_QUIT
      func.call @jask(%w, %q) : (!llvm.ptr, i64) -> ()
      work.wake %ready, %win
    }
    cf.br ^loop
  ^loop:
    %wk = layout.addr %w, @shwin::@wake : !llvm.ptr
    %rp = layout.addr %w, @shwin::@req : !llvm.ptr
    %vip = layout.addr %w, @shwin::@vidle : !llvm.ptr
    llvm.call @wait_reset(%wk) : (!llvm.ptr) -> ()
    llvm.store %c0, %vip atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %bits = llvm.atomicrmw xchg %rp, %c0 acq_rel : !llvm.ptr, i64
    %bc = layout.constant @SHW_R_CLOSE
    %bv = layout.constant @SHW_R_VIEW
    %bd = layout.constant @SHW_R_DRAW
    %xc = arith.andi %bits, %bc : i64
    %doclose = arith.cmpi ne, %xc, %c0 : i64
    scf.if %doclose {
      func.call @drop_views(%w) : (!llvm.ptr) -> ()
    }
    %clo = layout.load %w, @shwin::@closing atomic acquire : !llvm.ptr -> i64
    %live = arith.cmpi eq, %clo, %c0 : i64
    %xv = arith.andi %bits, %bv : i64
    %doview0 = arith.cmpi ne, %xv, %c0 : i64
    %doview = arith.andi %doview0, %live : i1
    scf.if %doview {
      func.call @lock(%w) : (!llvm.ptr) -> ()
      %nv = layout.load %w, @shwin::@next : !llvm.ptr -> !llvm.ptr
      %old = layout.load %w, @shwin::@view : !llvm.ptr -> !llvm.ptr
      %hn = llvm.icmp "ne" %nv, %z : !llvm.ptr
      scf.if %hn {
        layout.store %nv, %w, @shwin::@view : !llvm.ptr, !llvm.ptr
        layout.store %z, %w, @shwin::@next : !llvm.ptr, !llvm.ptr
      }
      func.call @unlock(%w) : (!llvm.ptr) -> ()
      %ho = llvm.icmp "ne" %old, %z : !llvm.ptr
      %fr = arith.andi %hn, %ho : i1
      scf.if %fr {
        func.call @shw_view_free(%old) : (!llvm.ptr) -> ()
      }
    }
    %dv = arith.ori %bd, %bv : i64
    %xd = arith.andi %bits, %dv : i64
    %dodraw0 = arith.cmpi ne, %xd, %c0 : i64
    %dodraw = arith.andi %dodraw0, %live : i1
    scf.if %dodraw {
      %v = layout.load %w, @shwin::@view : !llvm.ptr -> !llvm.ptr
      %hv = llvm.icmp "ne" %v, %z : !llvm.ptr
      scf.if %hv {
        %r = func.call @shw_draw(%w, %v, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %due = func.call @dirty(%v) : (!llvm.ptr) -> i1
        scf.if %due {
          // Waits while the display still holds a pending frame of this
          // surface (FIFO): what arrives meanwhile joins the next commit.
          %sf = layout.load %v, @shw_view::@surf : !llvm.ptr -> !llvm.ptr
          %cr = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
          %cp = layout.addr %w, @shwin::@commits : !llvm.ptr
          func.call @bump(%cp) : (!llvm.ptr) -> ()
        }
      }
    }
    %rd = layout.load %w, @shwin::@run_done atomic acquire : !llvm.ptr -> i64
    %ed = layout.load %w, @shwin::@read_done atomic acquire : !llvm.ptr -> i64
    %both = arith.andi %rd, %ed : i64
    %tasks_done = arith.cmpi ne, %both, %c0 : i64
    %closing = arith.xori %live, %true_c : i1
    %finished = arith.andi %closing, %tasks_done : i1
    cf.cond_br %finished, ^teardown, ^idle
  ^idle:
    %none = arith.cmpi eq, %bits, %c0 : i64
    scf.if %none {
      // shellwin_stat's SHW_ST_SETTLED may read 1 until a request.
      llvm.store %c1, %vip atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %wv = work.wait %wk
    }
    cf.br ^loop
  ^teardown:
    %ja = work.join %tj
    %jb = work.join %tr
    func.call @drop_views(%w) : (!llvm.ptr) -> ()
    %gp2 = llvm.mlir.addressof @shw_g : !llvm.ptr
    %gs2 = llvm.load %gp2 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %gl2 = layout.addr %gs2, @shw_global::@lock : !llvm.ptr
    llvm.call @mutex_lock(%gl2) : (!llvm.ptr) -> ()
    %cur = layout.load %gs2, @shw_global::@newest : !llvm.ptr -> !llvm.ptr
    %me = llvm.icmp "eq" %cur, %w : !llvm.ptr
    scf.if %me {
      layout.store %z, %gs2, @shw_global::@newest : !llvm.ptr, !llvm.ptr
    }
    llvm.call @mutex_unlock(%gl2) : (!llvm.ptr) -> ()
    func.call @put(%w) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^fail(%e: i64):
    func.call @report_open(%e) : (i64) -> ()
    work.wake %ready, %e
    func.call @put(%w) : (!llvm.ptr) -> ()
    return %e : i64
  }

  //===-- the window's client callbacks (hub task) ---------------------------===//

  func.func private @c_size(%w: !llvm.ptr, %width: i64, %height: i64, %scale: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %v = func.call @shw_view_new(%w, %width, %height, %scale) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %nov = llvm.icmp "eq" %v, %z : !llvm.ptr
    cf.cond_br %nov, ^fail, ^draw
  ^draw:
    %r = func.call @shw_draw(%w, %v, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %sc = layout.load %v, @shw_view::@scene : !llvm.ptr -> !llvm.ptr
    %sf = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %nosf = llvm.icmp "eq" %sf, %z : !llvm.ptr
    cf.cond_br %nosf, ^nosurf, ^commit
  ^nosurf:
    func.call @shw_view_free(%v) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^commit:
    layout.store %sf, %v, @shw_view::@surf : !llvm.ptr, !llvm.ptr
    // A fresh surface has a free buffer: the commit does not wait.
    %cr = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %old = layout.load %w, @shwin::@next : !llvm.ptr -> !llvm.ptr
    layout.store %v, %w, @shwin::@next : !llvm.ptr, !llvm.ptr
    %n = layout.load %w, @shwin::@sizes : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %w, @shwin::@sizes : i64, !llvm.ptr
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    // A view the task never adopted belongs to no one else.
    %ho = llvm.icmp "ne" %old, %z : !llvm.ptr
    scf.if %ho {
      func.call @shw_view_free(%old) : (!llvm.ptr) -> ()
    }
    %bv = layout.constant @SHW_R_VIEW
    func.call @ask(%w, %bv) : (!llvm.ptr, i64) -> ()
    return %sf : !llvm.ptr
  ^fail:
    return %z : !llvm.ptr
  }

  // Keys (down and repeat).  Everywhere: Ctrl+Shift+C / V copy and paste,
  // Page_Up / Page_Down (with or without Shift) a page, Shift + Up / Down
  // a row, Shift + Home / End the oldest line / the end, Ctrl-L clear.
  // While a line runs: Ctrl-C, Ctrl-Z, Return and BackSpace go to the
  // session.  Else the line editor (readline's keys).
  func.func private @c_key(%w: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %t = arith.constant true
    %ty8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %ty = arith.extui %ty8 : i8 to i64
    %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %val = arith.extsi %v32 : i32 to i64
    %c32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %code = arith.extsi %c32 : i32 to i64
    %md16 = layout.load %ev, @ui_event::@mods : !llvm.ptr -> i16
    %mods = arith.extui %md16 : i16 to i64
    %kev = layout.constant @UI_EV_KEY
    %iskey = arith.cmpi eq, %ty, %kev : i64
    %down = arith.cmpi sge, %val, %c1 : i64
    %mm = layout.constant @UI_MOD_META
    %ma = layout.constant @UI_MOD_ALT
    %mx = arith.andi %mods, %mm : i64
    %max = arith.andi %mods, %ma : i64
    %nometa = arith.cmpi eq, %mx, %c0 : i64
    %noalt = arith.cmpi eq, %max, %c0 : i64
    %p0 = arith.andi %iskey, %down : i1
    %p1 = arith.andi %p0, %nometa : i1
    %press = arith.andi %p1, %noalt : i1
    cf.cond_br %press, ^key, ^no
  ^no:
    return %c0 : i64
  ^key:
    %mc = layout.constant @UI_MOD_CTRL
    %ms = layout.constant @UI_MOD_SHIFT
    %xc = arith.andi %mods, %mc : i64
    %xs = arith.andi %mods, %ms : i64
    %ctrl = arith.cmpi ne, %xc, %c0 : i64
    %shift = arith.cmpi ne, %xs, %c0 : i64
    %kret = layout.constant @SHW_K_RETURN
    %kbs = layout.constant @SHW_K_BACKSPACE
    %kdel = layout.constant @SHW_K_DELETE
    %kl = layout.constant @SHW_K_LEFT
    %kr = layout.constant @SHW_K_RIGHT
    %ku = layout.constant @SHW_K_UP
    %kd = layout.constant @SHW_K_DOWN
    %kh = layout.constant @SHW_K_HOME
    %ke = layout.constant @SHW_K_END
    %kpu = layout.constant @SHW_K_PGUP
    %kpd = layout.constant @SHW_K_PGDN
    %ktab = layout.constant @SHW_K_TAB
    %kesc = layout.constant @SHW_K_ESCAPE
    %ka = layout.constant @SHW_K_A
    %kc = layout.constant @SHW_K_C
    %kee = layout.constant @SHW_K_E
    %kll = layout.constant @SHW_K_L
    %kuu = layout.constant @SHW_K_U
    %kv = layout.constant @SHW_K_V
    %kw = layout.constant @SHW_K_W
    %kz = layout.constant @SHW_K_Z
    %cret = func.call @key(%kret) : (i64) -> i64
    %cbs = func.call @key(%kbs) : (i64) -> i64
    %cdel = func.call @key(%kdel) : (i64) -> i64
    %cl = func.call @key(%kl) : (i64) -> i64
    %cr = func.call @key(%kr) : (i64) -> i64
    %cu = func.call @key(%ku) : (i64) -> i64
    %cd = func.call @key(%kd) : (i64) -> i64
    %ch = func.call @key(%kh) : (i64) -> i64
    %ce = func.call @key(%ke) : (i64) -> i64
    %cpu = func.call @key(%kpu) : (i64) -> i64
    %cpd = func.call @key(%kpd) : (i64) -> i64
    %ctab = func.call @key(%ktab) : (i64) -> i64
    %cesc = func.call @key(%kesc) : (i64) -> i64
    %ca = func.call @key(%ka) : (i64) -> i64
    %cc = func.call @key(%kc) : (i64) -> i64
    %cee = func.call @key(%kee) : (i64) -> i64
    %cll = func.call @key(%kll) : (i64) -> i64
    %cuu = func.call @key(%kuu) : (i64) -> i64
    %cv = func.call @key(%kv) : (i64) -> i64
    %cw = func.call @key(%kw) : (i64) -> i64
    %cz = func.call @key(%kz) : (i64) -> i64
    %kkp = layout.constant @SHW_K_KP_ENTER
    %ckp = func.call @key(%kkp) : (i64) -> i64
    // Keypad Enter is Return.
    %is_ret0 = arith.cmpi eq, %code, %cret : i64
    %is_kp = arith.cmpi eq, %code, %ckp : i64
    %is_ret = arith.ori %is_ret0, %is_kp : i1
    %is_bs = arith.cmpi eq, %code, %cbs : i64
    %is_del = arith.cmpi eq, %code, %cdel : i64
    %is_l = arith.cmpi eq, %code, %cl : i64
    %is_r = arith.cmpi eq, %code, %cr : i64
    %is_u = arith.cmpi eq, %code, %cu : i64
    %is_d = arith.cmpi eq, %code, %cd : i64
    %is_h = arith.cmpi eq, %code, %ch : i64
    %is_e = arith.cmpi eq, %code, %ce : i64
    %is_pu = arith.cmpi eq, %code, %cpu : i64
    %is_pd = arith.cmpi eq, %code, %cpd : i64
    %is_tab = arith.cmpi eq, %code, %ctab : i64
    %is_esc = arith.cmpi eq, %code, %cesc : i64
    %is_a = arith.cmpi eq, %code, %ca : i64
    %is_c = arith.cmpi eq, %code, %cc : i64
    %is_ee = arith.cmpi eq, %code, %cee : i64
    %is_ll = arith.cmpi eq, %code, %cll : i64
    %is_uu = arith.cmpi eq, %code, %cuu : i64
    %is_v = arith.cmpi eq, %code, %cv : i64
    %is_w = arith.cmpi eq, %code, %cw : i64
    %is_z = arith.cmpi eq, %code, %cz : i64
    %nctrl = arith.xori %ctrl, %t : i1
    %nshift = arith.xori %shift, %t : i1
    // Copy and paste.
    %cs = arith.andi %ctrl, %shift : i1
    %copy = arith.andi %cs, %is_c : i1
    %paste = arith.andi %cs, %is_v : i1
    cf.cond_br %copy, ^copy, ^k1
  ^copy:
    %cpr = func.call @shw_copy(%w) : (!llvm.ptr) -> i64
    return %c1 : i64
  ^k1:
    cf.cond_br %paste, ^paste, ^k2
  ^paste:
    func.call @paste(%w) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^k2:
    // Scrolling.
    %page = layout.load %w, @shwin::@page : !llvm.ptr -> i64
    %pg = arith.maxsi %page, %c1 : i64
    %npg = arith.subi %c0, %pg : i64
    %sn = arith.andi %shift, %nctrl : i1
    %sup = arith.andi %sn, %is_u : i1
    %sdn = arith.andi %sn, %is_d : i1
    %r0 = arith.select %is_pu, %npg, %c0 : i64
    %r1 = arith.select %is_pd, %pg, %r0 : i64
    %r2 = arith.select %sup, %m1, %r1 : i64
    %rows = arith.select %sdn, %c1, %r2 : i64
    %scroll = arith.cmpi ne, %rows, %c0 : i64
    cf.cond_br %scroll, ^scroll, ^k3
  ^scroll:
    func.call @shw_scroll(%w, %rows) : (!llvm.ptr, i64) -> ()
    return %c1 : i64
  ^k3:
    %shome = arith.andi %sn, %is_h : i1
    %send = arith.andi %sn, %is_e : i1
    %sabs = arith.ori %shome, %send : i1
    cf.cond_br %sabs, ^sabs, ^k4
  ^sabs:
    %fv = arith.extui %send : i1 to i64
    func.call @scroll_abs(%w, %fv) : (!llvm.ptr, i64) -> ()
    return %c1 : i64
  ^k4:
    %cnl = arith.andi %ctrl, %nshift : i1
    %clear = arith.andi %cnl, %is_ll : i1
    cf.cond_br %clear, ^clear, ^k5
  ^clear:
    func.call @shw_clear(%w) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^k5:
    %st = layout.load %w, @shwin::@state atomic acquire : !llvm.ptr -> i64
    %srun = layout.constant @SHW_S_RUNNING
    %sidle = layout.constant @SHW_S_IDLE
    %running = arith.cmpi eq, %st, %srun : i64
    %idle = arith.cmpi eq, %st, %sidle : i64
    cf.cond_br %running, ^run, ^k6
  ^run:
    %s = layout.load %w, @shwin::@session : !llvm.ptr -> !llvm.ptr
    %intr = arith.andi %cnl, %is_c : i1
    %stop = arith.andi %cnl, %is_z : i1
    cf.cond_br %intr, ^intr, ^r1
  ^intr:
    %x1 = llvm.call @sh_session_interrupt(%s) : (!llvm.ptr) -> i1
    return %c1 : i64
  ^r1:
    cf.cond_br %stop, ^stop, ^r2
  ^stop:
    %x2 = llvm.call @sh_session_stop(%s) : (!llvm.ptr) -> i1
    return %c1 : i64
  ^r2:
    // Return and BackSpace as the session's input reads them.
    %nl = llvm.mlir.addressof @s_nl : !llvm.ptr
    %dl = llvm.mlir.addressof @s_del : !llvm.ptr
    %ret_in = arith.andi %is_ret, %nctrl : i1
    %bs_in = arith.andi %is_bs, %nctrl : i1
    %inp = arith.ori %ret_in, %bs_in : i1
    cf.cond_br %inp, ^input, ^no
  ^input:
    %src = llvm.select %ret_in, %nl, %dl : i1, !llvm.ptr
    %q = llvm.call @sh_session_input(%s, %src, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %c1 : i64
  ^k6:
    cf.cond_br %idle, ^edit, ^no
  ^edit:
    cf.cond_br %is_ret, ^submit, ^e1
  ^submit:
    func.call @submit(%w) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^e1:
    cf.cond_br %is_tab, ^tab, ^e2
  ^tab:
    func.call @tab(%w) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^e2:
    cf.cond_br %is_esc, ^esc, ^e3
  ^esc:
    func.call @comp_hide(%w) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^e3:
    %aleft = layout.constant @LE_LEFT
    %aright = layout.constant @LE_RIGHT
    %awl = layout.constant @LE_WORD_LEFT
    %awr = layout.constant @LE_WORD_RIGHT
    %ahome = layout.constant @LE_HOME
    %aend = layout.constant @LE_END
    %abs = layout.constant @LE_BACKSPACE
    %adel = layout.constant @LE_DELETE
    %adwb = layout.constant @LE_DELETE_WORD_BACK
    %akill = layout.constant @LE_KILL_LINE
    %aprev = layout.constant @LE_HIST_PREV
    %anext = layout.constant @LE_HIST_NEXT
    %acancel = layout.constant @LE_CANCEL
    // Plain keys.
    %p_bs = arith.select %is_bs, %abs, %m1 : i64
    %p_del = arith.select %is_del, %adel, %p_bs : i64
    %p_l = arith.select %is_l, %aleft, %p_del : i64
    %p_r = arith.select %is_r, %aright, %p_l : i64
    %p_h = arith.select %is_h, %ahome, %p_r : i64
    %p_e = arith.select %is_e, %aend, %p_h : i64
    %p_u = arith.select %is_u, %aprev, %p_e : i64
    %plain = arith.select %is_d, %anext, %p_u : i64
    // With Ctrl.
    %q_c = arith.select %is_c, %acancel, %m1 : i64
    %q_a = arith.select %is_a, %ahome, %q_c : i64
    %q_e = arith.select %is_ee, %aend, %q_a : i64
    %q_u = arith.select %is_uu, %akill, %q_e : i64
    %q_w = arith.select %is_w, %adwb, %q_u : i64
    %q_bs = arith.select %is_bs, %adwb, %q_w : i64
    %q_l = arith.select %is_l, %awl, %q_bs : i64
    %withc = arith.select %is_r, %awr, %q_l : i64
    %a0 = arith.select %ctrl, %withc, %plain : i64
    %a = arith.select %shift, %m1, %a0 : i64
    %known = arith.cmpi sge, %a, %c0 : i64
    cf.cond_br %known, ^act, ^no
  ^act:
    func.call @act(%w, %a) : (!llvm.ptr, i64) -> ()
    return %c1 : i64
  }

  // Text (one code point per event): into the line, or the running job's
  // input.  Control characters come as key events too and act there.
  func.func private @c_text(%w: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %sp = arith.constant 32 : i8
    %del = arith.constant 127 : i8
    %some = arith.cmpi sgt, %n, %c0 : i64
    cf.cond_br %some, ^first, ^out
  ^first:
    %b = llvm.load %p : !llvm.ptr -> i8
    %ctl = arith.cmpi ult, %b, %sp : i8
    %isd = arith.cmpi eq, %b, %del : i8
    %skip = arith.ori %ctl, %isd : i1
    cf.cond_br %skip, ^out, ^text
  ^text:
    %st = layout.load %w, @shwin::@state atomic acquire : !llvm.ptr -> i64
    %srun = layout.constant @SHW_S_RUNNING
    %running = arith.cmpi eq, %st, %srun : i64
    scf.if %running {
      %s = layout.load %w, @shwin::@session : !llvm.ptr -> !llvm.ptr
      %q = llvm.call @sh_session_input(%s, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    } else {
      %c4 = arith.constant 4 : i64
      %tmp = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
      %k = arith.minsi %n, %c4 : i64
      %y = llvm.call @memcpy(%tmp, %p, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @insert(%w, %tmp, %k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    cf.br ^out
  ^out:
    return
  }

  // A left press at window point (x, y) anchors the selection there (hit
  // tested by the next frame).
  func.func @shw_press(%w: !llvm.ptr, %x: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @lock(%w) : (!llvm.ptr) -> ()
    layout.store %c1, %w, @shwin::@pp_on : i64, !llvm.ptr
    layout.store %x, %w, @shwin::@pp_x : i64, !llvm.ptr
    layout.store %y, %w, @shwin::@pp_y : i64, !llvm.ptr
    layout.store %c0, %w, @shwin::@pd_on : i64, !llvm.ptr
    layout.store %c1, %w, @shwin::@held : i64, !llvm.ptr
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %bd = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %bd) : (!llvm.ptr, i64) -> ()
    return
  }

  // A drag to (x, y) while the button is held moves the selection's
  // focus there.
  func.func @shw_drag(%w: !llvm.ptr, %x: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @lock(%w) : (!llvm.ptr) -> ()
    %h = layout.load %w, @shwin::@held : !llvm.ptr -> i64
    %held = arith.cmpi ne, %h, %c0 : i64
    scf.if %held {
      layout.store %c1, %w, @shwin::@pd_on : i64, !llvm.ptr
      layout.store %x, %w, @shwin::@pd_x : i64, !llvm.ptr
      layout.store %y, %w, @shwin::@pd_y : i64, !llvm.ptr
    }
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    scf.if %held {
      %bd = layout.constant @SHW_R_DRAW
      func.call @ask(%w, %bd) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @shw_release(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    func.call @lock(%w) : (!llvm.ptr) -> ()
    layout.store %c0, %w, @shwin::@held : i64, !llvm.ptr
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    return
  }

  // Pointer: the left button selects, the wheel scrolls.
  func.func private @c_pointer(%w: !llvm.ptr, %ev: !llvm.ptr, %x: i64, %y: i64) {
    %c0 = arith.constant 0 : i64
    %ty8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %ty = arith.extui %ty8 : i8 to i64
    %c32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %code = arith.extsi %c32 : i32 to i64
    %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %val = arith.extsi %v32 : i32 to i64
    %dy32 = layout.load %ev, @ui_event::@dy : !llvm.ptr -> i32
    %dy = arith.extsi %dy32 : i32 to i64
    %tb = layout.constant @UI_EV_BUTTON
    %tm = layout.constant @UI_EV_MOTION
    %tw = layout.constant @UI_EV_WHEEL
    %left = layout.constant @BTN_MOUSE
    %isb = arith.cmpi eq, %ty, %tb : i64
    %isl = arith.cmpi eq, %code, %left : i64
    %btn = arith.andi %isb, %isl : i1
    scf.if %btn {
      %dn = arith.cmpi ne, %val, %c0 : i64
      scf.if %dn {
        func.call @shw_press(%w, %x, %y) : (!llvm.ptr, i64, i64) -> ()
      } else {
        func.call @shw_release(%w) : (!llvm.ptr) -> ()
      }
    }
    %ism = arith.cmpi eq, %ty, %tm : i64
    scf.if %ism {
      func.call @shw_drag(%w, %x, %y) : (!llvm.ptr, i64, i64) -> ()
    }
    %isw = arith.cmpi eq, %ty, %tw : i64
    %moved = arith.cmpi ne, %dy, %c0 : i64
    %wheel = arith.andi %isw, %moved : i1
    scf.if %wheel {
      // A detent up (positive) shows earlier lines.
      %wr = layout.constant @SHW_WHEEL_ROWS
      %r0 = arith.muli %dy, %wr : i64
      %rows = arith.subi %c0, %r0 : i64
      func.call @shw_scroll(%w, %rows) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @c_focus(%w: !llvm.ptr, %on: i64) {
    layout.store %on, %w, @shwin::@focus atomic release : i64, !llvm.ptr
    %bd = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %bd) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @c_scheme(%w: !llvm.ptr, %scheme: i64) {
    %bd = layout.constant @SHW_R_DRAW
    func.call @ask(%w, %bd) : (!llvm.ptr, i64) -> ()
    return
  }

  // The window is gone: the foreground job is interrupted, the runner
  // frees the session (its jobs cancelled) and the reader drains the
  // output to its end; the view task then frees the rest.
  func.func private @c_close(%w: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    layout.store %m1, %w, @shwin::@win atomic release : i64, !llvm.ptr
    // Atomic with a submission: a line the runner starts from now on is
    // refused, one already starting is cancelled as it starts.  Before
    // @closing: the runner frees the session once it sees it.
    %s = layout.load %w, @shwin::@session : !llvm.ptr -> !llvm.ptr
    %x = llvm.call @sh_session_end(%s) : (!llvm.ptr) -> i1
    layout.store %c1, %w, @shwin::@closing atomic release : i64, !llvm.ptr
    %q = layout.constant @SHW_J_QUIT
    func.call @jask(%w, %q) : (!llvm.ptr, i64) -> ()
    %bc = layout.constant @SHW_R_CLOSE
    func.call @ask(%w, %bc) : (!llvm.ptr, i64) -> ()
    return
  }

  //===-- opening windows -----------------------------------------------------===//

  // A window (running line[0, len) first when line is not null); wait:
  // block until it opened or failed and return that.
  func.func private @open(%line: !llvm.ptr, %len: i64, %wait: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %gp = llvm.mlir.addressof @shw_g : !llvm.ptr
    %gs = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %nog = llvm.icmp "eq" %gs, %z : !llvm.ptr
    cf.cond_br %nog, ^out(%enodev : i64), ^make
  ^make:
    %w = func.call @shw_win_new() : () -> !llvm.ptr
    %now = llvm.icmp "eq" %w, %z : !llvm.ptr
    cf.cond_br %now, ^out(%enomem : i64), ^line
  ^line:
    %hasl = llvm.icmp "ne" %line, %z : !llvm.ptr
    %lok = scf.if %hasl -> (i1) {
      %b = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %b, %z : !llvm.ptr
      scf.if %got {
        %y = llvm.call @memcpy(%b, %line, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %b, %w, @shwin::@run_line : !llvm.ptr, !llvm.ptr
        layout.store %len, %w, @shwin::@run_len : i64, !llvm.ptr
      }
      scf.yield %got : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    cf.cond_br %lok, ^spawn, ^undo
  ^spawn:
    scf.if %wait {
      layout.store %c2, %w, @shwin::@refs : i64, !llvm.ptr
    }
    %t = work.spawn @view_main(%w) interactive
    %not = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %not, ^undo, ^started
  ^undo:
    func.call @shw_win_free(%w) : (!llvm.ptr) -> ()
    cf.br ^out(%enomem : i64)
  ^started:
    // The window's task lives until the window closed: nobody joins it.
    llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    %res = scf.if %wait -> (i64) {
      %rd = layout.addr %w, @shwin::@ready : !llvm.ptr
      %r = work.wait %rd
      func.call @put(%w) : (!llvm.ptr) -> ()
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    cf.br ^out(%res : i64)
  ^out(%rv: i64):
    return %rv : i64
  }

  func.func @shellwin_open() -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %r = func.call @open(%z, %c0, %f) : (!llvm.ptr, i64, i1) -> i64
    return %r : i64
  }

  func.func @shellwin_open_line(%line: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pos = arith.cmpi sgt, %len, %c0 : i64
    %hl = llvm.icmp "ne" %line, %z : !llvm.ptr
    %ok = arith.andi %pos, %hl : i1
    cf.cond_br %ok, ^open, ^out(%einval : i64)
  ^open:
    %t = arith.constant true
    %r = func.call @open(%line, %len, %t) : (!llvm.ptr, i64, i1) -> i64
    cf.br ^out(%r : i64)
  ^out(%rv: i64):
    return %rv : i64
  }

  func.func @shellwin_runner(%ctx: !llvm.ptr, %line: !llvm.ptr, %len: i64) -> i64 {
    %r = func.call @shellwin_open_line(%line, %len) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func private @launch(%ctx: !llvm.ptr) -> i64 {
    %r = func.call @shellwin_open() : () -> i64
    return %r : i64
  }

  func.func @shellwin_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hub = llvm.call @desk_hub_state() : () -> !llvm.ptr
    %nohub = llvm.icmp "eq" %hub, %z : !llvm.ptr
    cf.cond_br %nohub, ^out(%enodev : i64), ^alloc
  ^alloc:
    %gp = llvm.mlir.addressof @shw_g : !llvm.ptr
    %cur = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %started = llvm.icmp "ne" %cur, %z : !llvm.ptr
    cf.cond_br %started, ^out(%ebusy : i64), ^mem
  ^mem:
    %sz = layout.size @shw_global
    %g = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %nog = llvm.icmp "eq" %g, %z : !llvm.ptr
    cf.cond_br %nog, ^out(%enomem : i64), ^keys
  ^keys:
    %names = llvm.mlir.addressof @key_names : !llvm.ptr
    %lens = llvm.mlir.addressof @key_lens : !llvm.ptr
    %nk = layout.constant @SHW_KEYS
    %e = scf.for %i = %c0 to %nk step %c1 iter_args(%at = %c0) -> (i64) : i64 {
      %l = func.call @ld(%lens, %i) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %names[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %code = llvm.call @ui_key_lookup(%p, %l) : (!llvm.ptr, i64) -> i64
      layout.store %code, %g, @shw_global::@keys[%i] : i64, !llvm.ptr
      %n = arith.addi %at, %l : i64
      scf.yield %n : i64
    }
    // One start wins.
    %pair = llvm.cmpxchg %gp, %z, %g acq_rel acquire : !llvm.ptr, !llvm.ptr
    %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    cf.cond_br %won, ^register, ^lost
  ^lost:
    llvm.call @free(%g) : (!llvm.ptr) -> ()
    cf.br ^out(%ebusy : i64)
  ^register:
    %app = llvm.mlir.addressof @s_app : !llvm.ptr
    %name = llvm.mlir.addressof @s_name : !llvm.ptr
    %icon = llvm.mlir.addressof @s_icon : !llvm.ptr
    %fl = work.fn_addr @launch
    %ra = llvm.call @desk_app_register(%app, %name, %icon, %fl, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    // The launcher runs commands and lines in shell windows.
    %frun = work.fn_addr @shellwin_runner
    llvm.call @launcher_set_runner(%frun, %z) : (!llvm.ptr, !llvm.ptr) -> ()
    %r = arith.minsi %ra, %c0 : i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  //===-- inspection (tests) ---------------------------------------------------===//

  // The newest window with its lock held, and the registry's (both
  // released by @leave); null: none.
  func.func private @enter() -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %gp = llvm.mlir.addressof @shw_g : !llvm.ptr
    %gs = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %nog = llvm.icmp "eq" %gs, %z : !llvm.ptr
    cf.cond_br %nog, ^none, ^lock
  ^none:
    return %z : !llvm.ptr
  ^lock:
    %gl = layout.addr %gs, @shw_global::@lock : !llvm.ptr
    llvm.call @mutex_lock(%gl) : (!llvm.ptr) -> ()
    %w = layout.load %gs, @shw_global::@newest : !llvm.ptr -> !llvm.ptr
    %now = llvm.icmp "eq" %w, %z : !llvm.ptr
    scf.if %now {
      llvm.call @mutex_unlock(%gl) : (!llvm.ptr) -> ()
    } else {
      func.call @lock(%w) : (!llvm.ptr) -> ()
    }
    return %w : !llvm.ptr
  }
  func.func private @leave(%w: !llvm.ptr) {
    func.call @unlock(%w) : (!llvm.ptr) -> ()
    %gp = llvm.mlir.addressof @shw_g : !llvm.ptr
    %gs = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %gl = layout.addr %gs, @shw_global::@lock : !llvm.ptr
    llvm.call @mutex_unlock(%gl) : (!llvm.ptr) -> ()
    return
  }

  func.func @shellwin_stat(%key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %kw = layout.constant @SHW_ST_WIN
    %ks = layout.constant @SHW_ST_STATE
    %kf = layout.constant @SHW_ST_FIRST
    %ke = layout.constant @SHW_ST_END
    %kst = layout.constant @SHW_ST_STATUS
    %kc = layout.constant @SHW_ST_COMMITS
    %ksz = layout.constant @SHW_ST_SIZES
    %kfo = layout.constant @SHW_ST_FOLLOW
    %kse = layout.constant @SHW_ST_SETTLED
    %w = func.call @enter() : () -> !llvm.ptr
    %now = llvm.icmp "eq" %w, %z : !llvm.ptr
    cf.cond_br %now, ^none, ^read
  ^none:
    %isw = arith.cmpi eq, %key, %kw : i64
    %iss = arith.cmpi eq, %key, %ks : i64
    %m = arith.ori %isw, %iss : i1
    %r0 = arith.select %m, %m1, %enoent : i64
    return %r0 : i64
  ^read:
    %r = layout.addr %w, @shwin::@ring : !llvm.ptr
    %vw = layout.load %w, @shwin::@win : !llvm.ptr -> i64
    %vs = layout.load %w, @shwin::@state : !llvm.ptr -> i64
    %vf = layout.load %r, @shw_ring::@first : !llvm.ptr -> i64
    %ve = layout.load %r, @shw_ring::@end : !llvm.ptr -> i64
    %vst = layout.load %w, @shwin::@status : !llvm.ptr -> i64
    %vc = layout.load %w, @shwin::@commits : !llvm.ptr -> i64
    %vsz = layout.load %w, @shwin::@sizes : !llvm.ptr -> i64
    %vfo = layout.load %w, @shwin::@follow : !llvm.ptr -> i64
    %vid = layout.load %w, @shwin::@vidle atomic acquire : !llvm.ptr -> i64
    %vrq = layout.load %w, @shwin::@req atomic acquire : !llvm.ptr -> i64
    %vv = layout.load %w, @shwin::@view : !llvm.ptr -> !llvm.ptr
    %hasv = llvm.icmp "ne" %vv, %z : !llvm.ptr
    %clean = scf.if %hasv -> (i1) {
      %d = func.call @dirty(%vv) : (!llvm.ptr) -> i1
      %t = arith.constant true
      %nd = arith.xori %d, %t : i1
      scf.yield %nd : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    func.call @leave(%w) : (!llvm.ptr) -> ()
    %sidle = layout.constant @SHW_S_IDLE
    %se1 = arith.cmpi eq, %vs, %sidle : i64
    %se2 = arith.cmpi ne, %vid, %c0 : i64
    %se3 = arith.cmpi eq, %vrq, %c0 : i64
    %se12 = arith.andi %se1, %se2 : i1
    %se123 = arith.andi %se12, %se3 : i1
    %se = arith.andi %se123, %clean : i1
    %vse = arith.extui %se : i1 to i64
    %a00 = arith.cmpi eq, %key, %kse : i64
    %x00 = arith.select %a00, %vse, %einval : i64
    %a0 = arith.cmpi eq, %key, %kfo : i64
    %x0 = arith.select %a0, %vfo, %x00 : i64
    %a1 = arith.cmpi eq, %key, %ksz : i64
    %x1 = arith.select %a1, %vsz, %x0 : i64
    %a2 = arith.cmpi eq, %key, %kc : i64
    %x2 = arith.select %a2, %vc, %x1 : i64
    %a3 = arith.cmpi eq, %key, %kst : i64
    %x3 = arith.select %a3, %vst, %x2 : i64
    %a4 = arith.cmpi eq, %key, %ke : i64
    %x4 = arith.select %a4, %ve, %x3 : i64
    %a5 = arith.cmpi eq, %key, %kf : i64
    %x5 = arith.select %a5, %vf, %x4 : i64
    %a6 = arith.cmpi eq, %key, %ks : i64
    %x6 = arith.select %a6, %vs, %x5 : i64
    %a7 = arith.cmpi eq, %key, %kw : i64
    %x7 = arith.select %a7, %vw, %x6 : i64
    return %x7 : i64
  }

  func.func @shellwin_line(%seq: i64, %buf: !llvm.ptr, %cap: i64, %kind_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %emsgsize = arith.constant -90 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %w = func.call @enter() : () -> !llvm.ptr
    %now = llvm.icmp "eq" %w, %z : !llvm.ptr
    cf.cond_br %now, ^out(%enoent : i64), ^read
  ^read:
    %r = layout.addr %w, @shwin::@ring : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %k = func.call @shw_ring_info(%r, %seq, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %k, %c0 : i64
    %res = scf.if %ok -> (i64) {
      llvm.store %k, %kind_out : i64, !llvm.ptr
      %len = llvm.load %lenp : !llvm.ptr -> i64
      %fits = arith.cmpi sle, %len, %cap : i64
      %n = scf.if %fits -> (i64) {
        %c = func.call @shw_ring_copy(%r, %seq, %c0, %buf, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %c : i64
      } else {
        scf.yield %emsgsize : i64
      }
      scf.yield %n : i64
    } else {
      scf.yield %enoent : i64
    }
    func.call @leave(%w) : (!llvm.ptr) -> ()
    cf.br ^out(%res : i64)
  ^out(%rv: i64):
    return %rv : i64
  }

  func.func @shellwin_prompt(%buf: !llvm.ptr, %cap: i64) -> i64 {
    %enoent = arith.constant -2 : i64
    %eagain = arith.constant -11 : i64
    %emsgsize = arith.constant -90 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %w = func.call @enter() : () -> !llvm.ptr
    %now = llvm.icmp "eq" %w, %z : !llvm.ptr
    cf.cond_br %now, ^out(%enoent : i64), ^read
  ^read:
    %le = func.call @editor(%w) : (!llvm.ptr) -> !llvm.ptr
    %hle = llvm.icmp "ne" %le, %z : !llvm.ptr
    %res = scf.if %hle -> (i64) {
      %n = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
      %fits = arith.cmpi sle, %n, %cap : i64
      %r = scf.if %fits -> (i64) {
        %t = llvm.call @le_text(%le) : (!llvm.ptr) -> !llvm.ptr
        %y = llvm.call @memcpy(%buf, %t, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %n : i64
      } else {
        scf.yield %emsgsize : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %eagain : i64
    }
    func.call @leave(%w) : (!llvm.ptr) -> ()
    cf.br ^out(%res : i64)
  ^out(%rv: i64):
    return %rv : i64
  }

  func.func @shellwin_surface() -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %w = func.call @enter() : () -> !llvm.ptr
    %now = llvm.icmp "eq" %w, %z : !llvm.ptr
    cf.cond_br %now, ^out(%z : !llvm.ptr), ^read
  ^read:
    %v = layout.load %w, @shwin::@view : !llvm.ptr -> !llvm.ptr
    %nx = layout.load %w, @shwin::@next : !llvm.ptr -> !llvm.ptr
    %hn = llvm.icmp "ne" %nx, %z : !llvm.ptr
    %pick = llvm.select %hn, %nx, %v : i1, !llvm.ptr
    %hp = llvm.icmp "ne" %pick, %z : !llvm.ptr
    %sf = scf.if %hp -> (!llvm.ptr) {
      %s = layout.load %pick, @shw_view::@surf : !llvm.ptr -> !llvm.ptr
      scf.yield %s : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    func.call @leave(%w) : (!llvm.ptr) -> ()
    cf.br ^out(%sf : !llvm.ptr)
  ^out(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }
}
