// The on-screen shell window (guest/desktop/shellwin.mlir): its scrollback
// ring with the line index, a built view (scene, surface, the recycled
// line slots) and the window's shared state.
module {
  // Scrollback ring: bytes and lines (powers of two), the longest line
  // (longer output continues on a new line), tab stops.
  layout.const @SHW_RING_BYTES = 262144
  layout.const @SHW_RING_LINES = 4096
  layout.const @SHW_LINE_MAX = 2048
  layout.const @SHW_TAB = 8
  // Line kinds: command output, a command line as submitted (the prompt
  // drawn in the gutter), a background-job notice, a failing status.
  layout.const @SHW_L_OUT = 0
  layout.const @SHW_L_CMD = 1
  layout.const @SHW_L_NOTICE = 2
  layout.const @SHW_L_STATUS = 3

  // Window states: the session is being made, a line can be edited, a
  // line runs (keys go to the session's input).
  layout.const @SHW_S_STARTING = 0
  layout.const @SHW_S_IDLE = 1
  layout.const @SHW_S_RUNNING = 2

  // Requests to the window's view task (@shwin::@req) and to its runner
  // (@shwin::@jreq).
  layout.const @SHW_R_DRAW = 1
  layout.const @SHW_R_VIEW = 2
  layout.const @SHW_R_CLOSE = 4
  layout.const @SHW_J_RUN = 1
  layout.const @SHW_J_COMPLETE = 2
  layout.const @SHW_J_QUIT = 4

  // Completion candidates kept for the inline list, their text bytes.
  layout.const @SHW_COMP_MAX = 32
  layout.const @SHW_COMP_BYTES = 1024
  // Session output pipe and reader chunk (bytes); rows per wheel detent.
  layout.const @SHW_PIPE = 16384
  layout.const @SHW_READ = 4096
  layout.const @SHW_WHEEL_ROWS = 3

  // Keys the window binds (@shw_global::@keys, looked up by name once).
  layout.const @SHW_K_RETURN = 0
  layout.const @SHW_K_BACKSPACE = 1
  layout.const @SHW_K_DELETE = 2
  layout.const @SHW_K_LEFT = 3
  layout.const @SHW_K_RIGHT = 4
  layout.const @SHW_K_UP = 5
  layout.const @SHW_K_DOWN = 6
  layout.const @SHW_K_HOME = 7
  layout.const @SHW_K_END = 8
  layout.const @SHW_K_PGUP = 9
  layout.const @SHW_K_PGDN = 10
  layout.const @SHW_K_TAB = 11
  layout.const @SHW_K_ESCAPE = 12
  layout.const @SHW_K_A = 13
  layout.const @SHW_K_C = 14
  layout.const @SHW_K_E = 15
  layout.const @SHW_K_L = 16
  layout.const @SHW_K_U = 17
  layout.const @SHW_K_V = 18
  layout.const @SHW_K_W = 19
  layout.const @SHW_K_Z = 20
  layout.const @SHW_K_KP_ENTER = 21
  layout.const @SHW_KEYS = 22

  // shellwin_stat keys (the newest window).
  layout.const @SHW_ST_WIN = 0          // window handle, -1: none
  layout.const @SHW_ST_STATE = 1        // SHW_S_*, -1: no window
  layout.const @SHW_ST_FIRST = 2        // oldest line kept
  layout.const @SHW_ST_END = 3          // one past the newest line
  layout.const @SHW_ST_STATUS = 4       // the last line's status
  layout.const @SHW_ST_COMMITS = 5      // commits by the view task
  layout.const @SHW_ST_SIZES = 6        // views built by size
  layout.const @SHW_ST_FOLLOW = 7       // 1: the view follows the end
  layout.const @SHW_ST_SETTLED = 8      // 1: idle (no line running), the
                                        // view task asleep with no request
                                        // and nothing left to commit

  // shw_view_stat keys.
  layout.const @SHW_VS_SLOTS = 0        // line slots of the view
  layout.const @SHW_VS_TOP = 1          // first line drawn
  layout.const @SHW_VS_BOTTOM = 2       // one past the last line drawn
  layout.const @SHW_VS_LAID = 3         // lines laid out since the view was made
  layout.const @SHW_VS_ROWS = 4         // rows of line arg (-1: not drawn)
  layout.const @SHW_VS_ID = 5           // text command of line arg (-1: not drawn)

  // One line of the index: its first byte's position in the ring's byte
  // stream (monotonic), length, kind.
  layout.struct @shw_line expect_size 24 {
    layout.field @start : i64
    layout.field @len : i64
    layout.field @kind : i64
  }

  // The ring: line seq k is index entry k & lmask; bytes of stream
  // position p at bytes[p & bmask].  Lines [first, end) are kept; while
  // @open, line end - 1 is still being written.  @head is the first
  // line's start, @tail the next byte's position.
  layout.struct @shw_ring expect_size 72 {
    layout.field @bytes : !llvm.ptr
    layout.field @lines : !llvm.ptr
    layout.field @bmask : i64
    layout.field @lmask : i64
    layout.field @first : i64
    layout.field @end : i64
    layout.field @open : i64
    layout.field @head : i64
    layout.field @tail : i64
  }

  // A view's line slot: line seq k is drawn by slot k mod n.  @seq -1:
  // empty.  @sa / @sb the selection it shows, @y / @h its place, @ny the
  // place the frame being drawn gives it.
  layout.struct @shw_slot expect_size 88 {
    layout.field @seq : i64
    layout.field @len : i64
    layout.field @kind : i64
    layout.field @sa : i64
    layout.field @sb : i64
    layout.field @y : i64
    layout.field @h : i64
    layout.field @ny : i64
    layout.field @id_text : i64
    layout.field @id_gut : i64
    layout.field @id_mark : i64
  }

  // A built view (device px): scene and surface of one window size, the
  // slots, the editor block (prompt, line, caret, completion list), the
  // metrics, and what the scene shows now.
  layout.struct @shw_view {
    layout.field @scene : !llvm.ptr
    layout.field @surf : !llvm.ptr
    layout.field @w : i64
    layout.field @h : i64
    layout.field @scale : i64
    layout.field @scheme : i64
    layout.field @n : i64
    layout.field @slots : !llvm.ptr
    layout.field @px : i64
    layout.field @lh : i64
    layout.field @pad : i64
    layout.field @gut : i64              // gutter width (the prompt)
    layout.field @tw : i64               // text column width (wrap)
    layout.field @mark : i64             // status marker side
    layout.field @id_eprompt : i64
    layout.field @id_edit : i64
    layout.field @id_caret : i64
    layout.field @id_comp : i64
    layout.field @ed_gen : i64           // editor generation shown, -1: none
    layout.field @ed_cur : i64           // caret byte shown
    layout.field @ed_on : i64            // the editor block is shown
    layout.field @ed_y : i64
    layout.field @comp_gen : i64
    layout.field @comp_sel : i64
    layout.field @comp_n : i64
    layout.field @focus : i64
    layout.field @top : i64              // first line drawn
    layout.field @top_off : i64          // px of it above the text area
    layout.field @bottom : i64           // one past the last line drawn
    layout.field @laid : i64
    layout.field @ebuf : !llvm.ptr       // editor text copy
    layout.field @ecap : i64
    layout.field @lbuf : i8 count @SHW_LINE_MAX
    layout.field @cbuf : i8 count @SHW_COMP_BYTES
  }

  // One shell window.  @lock (a mutex, held only for short copies and
  // edits, never across a layout, a commit or a block) guards the ring,
  // the editor, the state, the scroll, selection and completion fields
  // and @next.  Scroll: @follow (the view keeps the end in sight) or the
  // anchor @top / @top_off; @sgen counts absolute changes, @sdelta the
  // rows asked for since the last frame; @mark the clear mark (Ctrl-L).
  // Selection: anchor @sa_* and focus @sb_* (line, byte), @sel 1 when
  // set; the pointer's press and drag points wait in @pp_* / @pd_* for
  // the view task's hit test.  Completion: the request copy @creq_*, the
  // list (@comp_n candidates, @comp_clen bytes at @comp_off of @comp_buf,
  // @comp_len bytes in all: the list's text, candidates two spaces apart),
  // @comp_sel, the word at @comp_start), shown while @comp_gen equals
  // @ed_gen.
  layout.struct @shwin {
    layout.field @lock : @mutex
    layout.field @ring : @shw_ring
    layout.field @refs : i64
    layout.field @session : !llvm.ptr
    layout.field @pipe : !llvm.ptr
    layout.field @task_run : !llvm.ptr
    layout.field @task_read : !llvm.ptr
    layout.field @wake : @wait
    layout.field @req : i64
    layout.field @jwake : @wait
    layout.field @jreq : i64
    layout.field @drain : @wait          // the reader took more bytes
    layout.field @ready : @wait          // open result for a waiting opener
    layout.field @consumed : i64         // bytes the reader took (atomic)
    layout.field @win : i64
    layout.field @state : i64
    layout.field @closing : i64
    layout.field @run_done : i64
    layout.field @read_done : i64
    layout.field @run_line : !llvm.ptr
    layout.field @run_len : i64
    layout.field @status : i64
    layout.field @focus : i64
    layout.field @page : i64             // rows of a page (the view's)
    layout.field @follow : i64
    layout.field @top : i64
    layout.field @top_off : i64
    layout.field @sgen : i64
    layout.field @sdelta : i64
    layout.field @mark : i64
    layout.field @sel : i64
    layout.field @sa_seq : i64
    layout.field @sa_off : i64
    layout.field @sb_seq : i64
    layout.field @sb_off : i64
    layout.field @pp_on : i64
    layout.field @pp_x : i64
    layout.field @pp_y : i64
    layout.field @pd_on : i64
    layout.field @pd_x : i64
    layout.field @pd_y : i64
    layout.field @held : i64
    layout.field @ed_gen : i64
    layout.field @comp_busy : i64
    layout.field @comp_gen : i64
    layout.field @comp_n : i64
    layout.field @comp_sel : i64
    layout.field @comp_start : i64
    layout.field @comp_len : i64
    layout.field @comp_off : i64 count @SHW_COMP_MAX
    layout.field @comp_clen : i64 count @SHW_COMP_MAX
    layout.field @comp_buf : i8 count @SHW_COMP_BYTES
    layout.field @creq : !llvm.ptr
    layout.field @creq_len : i64
    layout.field @creq_cur : i64
    layout.field @creq_gen : i64
    layout.field @view : !llvm.ptr
    layout.field @next : !llvm.ptr
    layout.field @sizes : i64
    layout.field @commits : i64
    layout.field @vidle : i64            // 1 while the view task sleeps with no request taken
    layout.field @client : @desk_client
  }

  // Window registry: key codes looked up once, the newest open window
  // (shellwin_stat), under @lock (a mutex: a window's own lock nests
  // inside it).
  layout.struct @shw_global {
    layout.field @lock : @mutex
    layout.field @newest : !llvm.ptr
    layout.field @keys : i64 count @SHW_KEYS
  }
}
