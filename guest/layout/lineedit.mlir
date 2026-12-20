// Shell line editor state, owned by guest/apps/lineedit.mlir (le_create
// allocates one zeroed @lineedit; history entries are heap copies).
module {
  layout.struct @lineedit_hist expect_size 16 {
    layout.field @ptr : !llvm.ptr
    layout.field @len : i64
  }

  layout.const @LE_MAX = 65535          // longest line (bytes)
  layout.const @LE_HIST = 32            // history ring entries (a power of two)

  // Editing actions (le_action; le_feed maps keys and VT sequences to
  // them).  Nonzero: le_feed's parser uses 0 for "no action".
  layout.const @LE_LEFT = 1             // cursor one grapheme cluster left
  layout.const @LE_RIGHT = 2            // ... right
  layout.const @LE_WORD_LEFT = 3        // start of the word before the cursor
  layout.const @LE_WORD_RIGHT = 4       // end of the word after it
  layout.const @LE_HOME = 5             // start of the line
  layout.const @LE_END = 6              // end of the line
  layout.const @LE_BACKSPACE = 7        // remove the cluster before the cursor
  layout.const @LE_DELETE = 8           // remove the cluster at the cursor
  layout.const @LE_DELETE_WORD_BACK = 9 // remove back to the word's start
  layout.const @LE_KILL_LINE = 10       // empty the line
  layout.const @LE_HIST_PREV = 11       // older history line
  layout.const @LE_HIST_NEXT = 12       // newer history line (then empty)
  layout.const @LE_SUBMIT = 13          // line complete: le_action 1
  layout.const @LE_CANCEL = 14          // line dropped: le_action 2
  layout.const @LE_COMPLETE = 15        // completion requested: le_action 3

  layout.struct @lineedit expect_size 920 {
    layout.field @pt : !llvm.ptr        // the line (lib/container/piecetab.mlir)
    layout.field @cur : i64             // cursor, byte offset
    layout.field @esc : i64             // 0, 1 after ESC, 2 in CSI/SS3
    layout.field @p1 : i64              // CSI parameters: first, after ';'
    layout.field @p2 : i64
    layout.field @semi : i64            // a ';' was seen
    layout.field @after_cr : i64        // last byte was CR
    layout.field @hist_count : i64
    layout.field @hist_next : i64       // next ring slot
    layout.field @hist_pos : i64        // shown position, 0 = edited line
    layout.field @sink : !llvm.ptr      // fn(ctx, ptr, len)
    layout.field @sink_ctx : !llvm.ptr
    layout.field @echo_len : i64
    layout.field @echo : i8 count 256
    layout.field @hist : @lineedit_hist count @LE_HIST
    layout.field @text : !llvm.ptr      // linear copy of the line
    layout.field @text_cap : i64        // its size, at least the line's length
    layout.field @text_ok : i64         // 1: @text holds the current line
    layout.field @utf : i8 count 8      // UTF-8 sequence being typed
    layout.field @utf_have : i64        // its bytes so far
    layout.field @utf_need : i64        // its length (0: none)
  }
}
