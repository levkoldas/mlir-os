// The notification cards (guest/desktop/cards.mlir): card states and the
// cards' state.
module {
  layout.const @CARDS_MAX = 4           // cards shown at once (the newest)
  layout.const @CARDS_SLOTS = 8         // shown plus leaving
  layout.const @CARD_FREE = 0
  layout.const @CARD_LIVE = 1
  layout.const @CARD_LEAVING = 2        // sliding out; freed when it lands
  // Work requests (@req bits).
  layout.const @CARDS_R_REBUILD = 1     // display or scheme

  // A card: the notification it shows (id, its @updated when drawn), its
  // scene, surface and region, where it stands (y, height), and two flags
  // other contexts set: @done (the leave motion landed: the compositor's
  // loop) and @dismiss (clicked: the hub task).  @owner: the @cards.
  layout.struct @card {
    layout.field @owner : !llvm.ptr
    layout.field @id : i64
    layout.field @updated : i64
    layout.field @state : i64
    layout.field @scene : !llvm.ptr
    layout.field @surf : !llvm.ptr
    layout.field @region : i64
    layout.field @y : i64
    layout.field @h : i64
    layout.field @done : i64
    layout.field @dismiss : i64
  }

  layout.struct @cards {
    layout.field @slot : i64
    layout.field @req : i64
    layout.field @dw : i64
    layout.field @dh : i64
    layout.field @scale : i64
    layout.field @snap : !llvm.ptr     // NOTIFY_MAX @notification records
    layout.field @card : @card count @CARDS_SLOTS
  }
}
