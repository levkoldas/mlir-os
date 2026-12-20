// The dock (guest/desktop/dock.mlir): states, work requests and the
// dock's state.
module {
  // Work requests (@req bits).
  layout.const @DOCK_R_APPS = 1         // apps, windows or focus changed
  layout.const @DOCK_R_REBUILD = 2      // display or scheme
  layout.const @DOCK_R_TOGGLE = 4       // Super + D
  layout.const @DOCK_R_REVEAL = 8       // the pointer reached the bottom edge
  layout.const @DOCK_R_LEAVE = 16       // the pointer left the dock or the edge
  layout.const @DOCK_R_POINTER = 32     // motion or a click over the dock
  layout.const @DOCK_R_SETTINGS = 64    // SET_DOCK_AUTOHIDE changed
  // Height of the reveal edge (logical px).
  layout.const @DOCK_EDGE = 2
  layout.const @DOCK_IDS = 1024         // DESK_APPS x DESK_APP_ID

  // Written by other contexts under @lock: @req (atomic or), the pointer
  // (@px, @py: latest position over the dock, -1 none; @cx, @cy: a
  // pending click).  The rest belongs to the chrome task: @shown (the
  // layer is up or rising), @user_hidden (Super + D hid an always-shown
  // dock), the apps as desk_apps gave them (@apps, @napps), the ids the
  // scene shows (@ids, @nshown), per app its group (transform push) and
  // dot command and the dot state drawn (0 none, 1 running, 2 focused),
  // the hovered app and the tooltip's deadline, the dock's rect.
  layout.struct @dock {
    layout.field @lock : i64
    layout.field @slot : i64
    layout.field @req : i64
    layout.field @px : i64
    layout.field @py : i64
    layout.field @cx : i64
    layout.field @cy : i64
    layout.field @dw : i64
    layout.field @dh : i64
    layout.field @scale : i64
    layout.field @autohide : i64
    layout.field @shown : i64
    layout.field @user_hidden : i64
    layout.field @edge : i64
    layout.field @region : i64
    layout.field @scene : !llvm.ptr
    layout.field @surf : !llvm.ptr
    layout.field @tip_scene : !llvm.ptr
    layout.field @tip_surf : !llvm.ptr
    layout.field @apps : !llvm.ptr
    layout.field @napps : i64
    layout.field @nshown : i64
    layout.field @ids : i8 count @DOCK_IDS
    layout.field @group : i64 count @DESK_APPS
    layout.field @dot : i64 count @DESK_APPS
    layout.field @dotst : i64 count @DESK_APPS
    layout.field @hover : i64
    layout.field @tip_at : i64
    layout.field @x : i64
    layout.field @y : i64
    layout.field @w : i64
    layout.field @h : i64
  }
}
