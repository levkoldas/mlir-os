// Launcher search model of guest/desktop/launcher.mlir: the index of
// launchable items, the table of recent uses with their frecency, and the
// query result record.
module {
  // Item and result kinds.
  layout.const @LK_CMD = 1              // a shell command (key: its name)
  layout.const @LK_ACTION = 2           // a desktop action (key: LA_* name)
  layout.const @LK_APP = 3              // an app (key: its app id)
  layout.const @LK_LINE = 4             // a command line (key: the line)

  // Action registry (launcher_action_add): at most LA_MAX actions, string
  // fields with their NUL (bytes).
  layout.const @LA_MAX = 16
  layout.const @LA_ID = 32
  layout.const @LA_LABEL = 64
  layout.const @LA_SYN = 64

  // A registered action: id (the key of its uses), label, synopsis (shown
  // right-aligned, e.g. its key binding; may be empty), fn(ctx) -> 0 |
  // -errno run off the hub task.
  layout.struct @la_action expect_size 200 {
    layout.field @id : i8 count @LA_ID
    layout.field @label : i8 count @LA_LABEL
    layout.field @syn : i8 count @LA_SYN
    layout.field @idlen : i64
    layout.field @llen : i64
    layout.field @slen : i64
    layout.field @fn : !llvm.ptr
    layout.field @ctx : !llvm.ptr
  }

  // The registry: actions (append-only, published by a release store of
  // @count) and the command-line runner (fn(ctx, line, len) -> 0 |
  // -errno: the shell window's), both under @lock.
  layout.struct @la_registry expect_size 3232 {
    layout.field @lock : i64
    layout.field @count : i64
    layout.field @runner : !llvm.ptr
    layout.field @runner_ctx : !llvm.ptr
    layout.field @acts : @la_action count @LA_MAX
  }

  // Which text of a result the match positions index (@lx_result::@field).
  layout.const @LQ_LABEL = 0
  layout.const @LQ_SYNOPSIS = 1

  // Match positions kept per result (the first ones of the pattern).
  layout.const @LX_POS_MAX = 32
  layout.const @LX_HQ_MAX = 64          // bytes of a query kept for rescoring

  // Recent uses: LR_MAX entries, most recent first.  Ranks are fixed point
  // (LR_RANK_ONE per use); the table ages once the ranks sum past
  // LR_MAXAGE uses (zoxide's _ZO_MAXAGE).  Frecency multipliers by the
  // time since the last use (zoxide Dir::score), in quarters: under an
  // hour x4, a day x2, a week x1/2, older x1/4.
  layout.const @LR_MAX = 32
  layout.const @LR_KEY_MAX = 232        // longest key (bytes)
  layout.const @LR_RANK_ONE = 256
  layout.const @LR_MAXAGE = 1000
  layout.const @LR_HOUR = 3600
  layout.const @LR_DAY = 86400
  layout.const @LR_WEEK = 604800
  layout.const @LR_BOOST = 2            // score per doubling of frecency
  // Encoded table: a count byte, then per entry kind (u8), key length
  // (u8), rank (u32 LE), last use (i64 LE, unix s), key.
  layout.const @LR_ENC_HEAD = 14
  layout.const @LR_ENC_MAX = 7873       // 1 + LR_MAX * (14 + LR_KEY_MAX)

  // One recent use.  @item is the index item it boosts (LK_CMD, LK_ACTION,
  // LK_APP; -1 for lines and for keys the index lacks), resolved after
  // every change of the index or the table (not stored).
  layout.struct @lr_entry expect_size 256 {
    layout.field @kind : i32
    layout.field @len : i32
    layout.field @rank : i32
    layout.field @item : i32
    layout.field @last : i64            // unix seconds of the last use
    layout.field @key : i8 count @LR_KEY_MAX
  }

  // One launchable item of the index.  Strings are not copied: command
  // strings live in the shell's command table, action strings in the
  // launcher's constants.  @recent is the slot of its recent entry or -1.
  layout.struct @lx_item expect_size 88 {
    layout.field @kind : i64
    layout.field @id : i64              // LK_CMD table index, action or app slot
    layout.field @key : !llvm.ptr
    layout.field @klen : i64
    layout.field @label : !llvm.ptr
    layout.field @llen : i64
    layout.field @detail : !llvm.ptr
    layout.field @dlen : i64
    layout.field @syn : !llvm.ptr
    layout.field @slen : i64
    layout.field @recent : i64
  }

  // A query result.  @item: the index item (LK_CMD, LK_ACTION, LK_APP),
  // the recent slot (a recent LK_LINE) or -1 (the query offered as a
  // literal command line).  @pos: byte offsets in the text @field names
  // of the first @npos matched pattern code points.  @tier 1 for a label
  // match, 0 for a synopsis match; @order the item's place in the index
  // (recent lines after the items).
  layout.struct @lx_result expect_size 248 {
    layout.field @kind : i64
    layout.field @item : i64
    layout.field @field : i64
    layout.field @score : i64
    layout.field @tier : i64
    layout.field @order : i64
    layout.field @label : !llvm.ptr
    layout.field @llen : i64
    layout.field @detail : !llvm.ptr
    layout.field @dlen : i64
    layout.field @syn : !llvm.ptr
    layout.field @slen : i64
    layout.field @key : !llvm.ptr
    layout.field @klen : i64
    layout.field @npos : i64
    layout.field @pos : i32 count @LX_POS_MAX
  }

  // The launcher model (launcher_new).
  layout.struct @launcher {
    layout.field @items : !llvm.ptr     // @lx_item array
    layout.field @nitems : i64
    // The last query's matching items (incremental rescoring): @hits
    // holds @nhits ascending item indices (i32, capacity @nitems) of the
    // items query @hq (@hqlen bytes) matched; valid while @hvalid is 1.
    layout.field @hits : !llvm.ptr
    layout.field @nhits : i64
    layout.field @hvalid : i64
    layout.field @hqlen : i64
    layout.field @hq : i8 count @LX_HQ_MAX
    layout.field @nrecent : i64
    layout.field @recent : @lr_entry count @LR_MAX
  }

  // The overlay (guest/desktop/launcherui.mlir).  Label run slots per row:
  // alternating Body regular / semibold text commands, so matched runs
  // are emphasised; the last regular slot takes the rest of a label with
  // more runs.
  layout.const @LUI_RUNS = 10
  layout.const @LUI_CAP = 192           // scene commands
  layout.const @LUI_TEXT = 256          // bytes of an ellipsized string
  layout.const @LUI_RECENT = 5          // rows of the empty query (DESIGN)
  layout.const @LUI_QUEUE = 64          // events queued for the task
  // Pending work bits (@lui::@bits).
  layout.const @LUI_B_OPEN = 1          // the binding took the grab: open
  layout.const @LUI_B_APPS = 2          // apps changed: rebuild the index
  layout.const @LUI_B_STYLE = 4         // scheme or display changed
  layout.const @LUI_B_LOST = 8          // the hub took the grab away (lock)
  // Row message (@lui::@msg): none, no runner, a failure (@lui::@err).
  layout.const @LUI_M_NONE = 0
  layout.const @LUI_M_NOSHELL = 1
  layout.const @LUI_M_FAILED = 2

  layout.struct @lui_row {
    layout.field @runs : i64 count @LUI_RUNS
    layout.field @detail : i64
    layout.field @syn : i64
  }

  // The overlay's state: everything but @lock, @grabbed, @bits, @head,
  // @tail, @q and @wake belongs to the launcher task; those are the
  // hand-over from the hub task's callbacks (@lock guards the queue).
  layout.struct @lui {
    layout.field @lock : i64
    layout.field @grabbed : i64         // 1 from the grab to the ungrab
    layout.field @bits : i64            // LUI_B_*
    layout.field @head : i64
    layout.field @tail : i64
    layout.field @lost : i64            // events dropped on a full queue
    layout.field @wake : @wait
    layout.field @q : @ui_event count @LUI_QUEUE
    layout.field @lx : !llvm.ptr
    layout.field @le : !llvm.ptr
    layout.field @scene : !llvm.ptr
    layout.field @surf : !llvm.ptr
    layout.field @apps : !llvm.ptr      // @desk_app copies (DESK_APPS)
    layout.field @shown : i64           // the layer is shown (or showing)
    layout.field @stale : i64           // scene to rebuild before showing
    layout.field @nacts : i64           // registered actions indexed
    layout.field @drawn : i64           // query bytes of the last commit
    layout.field @scale : i64
    layout.field @x : i64               // panel rect (device px)
    layout.field @y : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @n : i64               // results shown
    layout.field @sel : i64
    layout.field @msg : i64             // LUI_M_* on the selected row
    layout.field @err : i64
    layout.field @id_query : i64
    layout.field @id_caret : i64
    layout.field @id_hair : i64
    layout.field @id_sel : i64
    layout.field @rows : @lui_row count @TH_LAUNCHER_ROWS
    layout.field @res : @lx_result count @TH_LAUNCHER_ROWS
    layout.field @text : i8 count @LUI_TEXT
    layout.field @style : @comp_style
    layout.field @client : @desk_client // the grab's operations
  }

  // Evdev key codes the overlay and the viewer window handle (linux input-event-codes.h, the
  // codes io/ui.mlir reports).
  layout.const @KEY_ESC = 1
  layout.const @KEY_1 = 2
  layout.const @KEY_BACKSPACE = 14
  layout.const @KEY_TAB = 15
  layout.const @KEY_Q = 16
  layout.const @KEY_W = 17
  layout.const @KEY_U = 22
  layout.const @KEY_ENTER = 28
  layout.const @KEY_F = 33
  layout.const @KEY_SPACE = 57
  layout.const @KEY_KPENTER = 96
  layout.const @KEY_HOME = 102
  layout.const @KEY_UP = 103
  layout.const @KEY_LEFT = 105
  layout.const @KEY_RIGHT = 106
  layout.const @KEY_END = 107
  layout.const @KEY_DOWN = 108
  layout.const @KEY_DELETE = 111
}
