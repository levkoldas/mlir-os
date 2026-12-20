// The top bar (guest/desktop/bar.mlir): status item ids, thresholds and
// the bar's state.
module {
  // Status items, right to left after the clock: CPU, network, store,
  // volume, clock (the rightmost).
  layout.const @BAR_CPU = 0
  layout.const @BAR_NET = 1
  layout.const @BAR_STORE = 2
  layout.const @BAR_VOL = 3
  layout.const @BAR_CLOCK = 4
  layout.const @BAR_ITEMS = 5
  layout.const @BAR_VARIANTS = 4        // icon variants per item at most
  layout.const @BAR_STR = 32            // bytes of an item's text
  layout.const @BAR_TITLE = 192         // bytes of the ellipsized title
  // A title of which fewer code points fit before the ellipsis is hidden.
  layout.const @BAR_TITLE_MIN = 3
  layout.const @BAR_ICON_SLOTS = 20     // BAR_ITEMS x BAR_VARIANTS
  layout.const @BAR_STR_BYTES = 160     // BAR_ITEMS x BAR_STR
  // Warning and critical thresholds (docs/DESIGN.md State Is Rare: the colour
  // shows only while the condition holds): CPU busy at least 90 % over 5
  // consecutive 1 s samples; store use 90 % / 98 %.
  layout.const @BAR_CPU_WARN_PM = 900
  layout.const @BAR_CPU_WARN_SAMPLES = 5
  layout.const @BAR_STORE_WARN_PM = 900
  layout.const @BAR_STORE_CRIT_PM = 980
  // Work requests (@req bits): rebuild the scene (display, scheme), the
  // lock state changed (the sysstat subscription follows it).
  layout.const @BAR_R_REBUILD = 1
  layout.const @BAR_R_LOCK = 2

  // The bar.  Written by other contexts under @lock: @req, @click_x and
  // the sampled values (@have .. @cpu_hot); everything else belongs to
  // the chrome task.  @vis: the items in the scene (bit k); the item
  // arrays hold what the scene shows (texts, colour roles, the icon
  // variant shown) and where (the right edge of each text); @title_l /
  // @title_r bound the title: TH_SP_MD inside the pips' right edge and
  // the status items' left edge.
  layout.struct @bar {
    layout.field @lock : i64
    layout.field @slot : i64
    layout.field @req : i64
    layout.field @click_x : i64
    layout.field @have : i64
    layout.field @cpu_pm : i64
    layout.field @rx_bps : i64
    layout.field @tx_bps : i64
    layout.field @link : i64
    layout.field @store_total : i64
    layout.field @store_used : i64
    layout.field @cpu_hot : i64
    layout.field @sub : i64
    layout.field @link_seen : i64
    layout.field @dw : i64
    layout.field @dh : i64
    layout.field @scale : i64
    layout.field @scene : !llvm.ptr
    layout.field @surf : !llvm.ptr
    layout.field @region : i64
    layout.field @vis : i64
    layout.field @ws_cur : i64
    layout.field @ws_occ : i64
    layout.field @pip_mark : i64 count @DESK_WORKSPACES
    layout.field @pip_text : i64 count @DESK_WORKSPACES
    layout.field @title_id : i64
    layout.field @title_len : i64
    layout.field @title_l : i64         // the title's free span [l, r) (device px)
    layout.field @title_r : i64
    layout.field @title : i8 count @BAR_TITLE
    layout.field @item_text : i64 count @BAR_ITEMS
    layout.field @item_right : i64 count @BAR_ITEMS
    layout.field @item_len : i64 count @BAR_ITEMS
    layout.field @item_var : i64 count @BAR_ITEMS
    layout.field @item_trole : i64 count @BAR_ITEMS
    layout.field @item_irole : i64 count @BAR_ITEMS
    layout.field @item_icon : i64 count @BAR_ICON_SLOTS
    layout.field @item_str : i8 count @BAR_STR_BYTES
  }
}
