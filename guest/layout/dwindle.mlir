// Dwindle tiling tree of guest/desktop/dwindle.mlir: a binary tree of
// splits over at most DW_MAX_WINDOWS leaves in a fixed node arena inside
// the caller's @dwindle record (no heap).
module {
  layout.const @DW_MAX_WINDOWS = 64
  layout.const @DW_MAX_NODES = 127      // 64 leaves + 63 splits
  layout.const @DW_MAX_EXTENT = 65535   // largest area width / height (px)
  layout.const @DW_NONE = -1            // no node / not a window

  // Directions of dw_move, dw_resize and dw_neighbor.
  layout.const @DW_LEFT = 0
  layout.const @DW_RIGHT = 1
  layout.const @DW_UP = 2
  layout.const @DW_DOWN = 3

  // Split ratio: the first child's share in 1/65536 of the split node's
  // width (side by side) or height (top / bottom), 0.1 .. 0.9.
  layout.const @DW_RATIO_ONE = 65536
  layout.const @DW_RATIO_HALF = 32768
  layout.const @DW_RATIO_MIN = 6554
  layout.const @DW_RATIO_MAX = 58982

  // dw_init flags: DW_F_PRESERVE_SPLIT keeps every split's direction
  // (Hyprland dwindle:preserve_split); without it a split that was not
  // toggled follows its box's aspect ratio at every layout.
  layout.const @DW_F_PRESERVE_SPLIT = 1
  // Node flags: children top / bottom (else left / right); direction
  // pinned by dw_toggle_split.
  layout.const @DW_N_SPLIT_V = 1
  layout.const @DW_N_PINNED = 2

  // A node (32 bytes, two per cache line): a leaf holds a window id
  // (>= 0), a split DW_NONE and two children (node indices < 127, DW_NONE
  // for none).  Free nodes are chained through @parent.  The box is the
  // node's area from the last layout (gaps not applied).
  layout.struct @dw_node expect_size 32 {
    layout.field @win : i64
    layout.field @x : i32
    layout.field @y : i32
    layout.field @w : i32
    layout.field @h : i32
    layout.field @ratio : i16           // unsigned
    layout.field @parent : i8
    layout.field @kids : i8 count 2
    layout.field @flags : i8
  }

  layout.struct @dwindle expect_size 4096 {
    layout.field @root : i32            // node index or DW_NONE
    layout.field @count : i32           // windows
    layout.field @free : i32            // free node list head
    layout.field @flags : i32           // DW_F_*
    layout.field @ax : i32              // area of the last dw_layout
    layout.field @ay : i32
    layout.field @aw : i32
    layout.field @ah : i32
    layout.field @nodes : @dw_node count @DW_MAX_NODES
  }

  // One window's rectangle from dw_layout: the client area inside its
  // border.
  layout.struct @dw_rect expect_size 24 {
    layout.field @win : i64
    layout.field @x : i32
    layout.field @y : i32
    layout.field @w : i32
    layout.field @h : i32
  }
}
